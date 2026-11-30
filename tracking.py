"""Native MLflow tracing and independent lineage checks."""

from contextlib import contextmanager
import json
import os

from runtime import fingerprint, require


def configure_local_tracing(mlflow, experiment_id):
    from mlflow.entities.trace_location import MlflowExperimentLocation

    require(mlflow.get_tracking_uri().startswith("sqlite:///"), "Live tracing requires local SQLite")
    require(mlflow.get_current_active_span() is None, "Expected no pre-existing active trace")
    # MLflow also derives an OTLP metrics endpoint from the base URL, even when
    # trace dual export is disabled. Keep both signals local in this CLI process.
    for key in ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
                "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT"):
        os.environ.pop(key, None)
    mlflow.tracing.set_destination(MlflowExperimentLocation(experiment_id=experiment_id))


@contextmanager
def span(mlflow, name, **kwargs):
    with mlflow.start_span(name, **kwargs) as current:
        require(current.trace_id != "MLFLOW_NO_OP_SPAN_TRACE_ID", f"MLflow tracing unavailable: {name}")
        try:
            yield current
        except Exception as exc:
            # Keep exceptions that may render input objects out of the stored trace.
            raise RuntimeError(f"{name} failed ({type(exc).__name__})") from None


def inspect_stored(mlflow, run_id, trace_id, expected, outputs, stages, root_name="tabicl.adult_smoke", prompt_uri=None):
    """Read persisted spans and verify the complete application payload allowlist."""
    trace = mlflow.get_trace(trace_id, flush=True)
    require(trace is not None and trace.info.trace_metadata.get("mlflow.sourceRun") == run_id,
            f"Persisted trace has missing or incorrect run association: {trace_id}")
    root, *children = sorted(trace.data.spans, key=lambda item: item.start_time_ns)
    require(root.name == root_name and root.parent_id is None and root.inputs == expected
            and root.outputs == outputs and [item.name for item in children] == stages,
            f"Stored trace structure or application metadata mismatch: {trace_id}")
    prompt_uri = prompt_uri or expected.get("context", {}).get("uri")
    boundaries = []
    for item in (root, *children):
        require(not item.events and item.start_time_ns < item.end_time_ns,
                f"Unexpected event or missing stage timing: {item.name}")
        require(set(item.attributes) <= {"mlflow.traceRequestId", "mlflow.spanType",
                "mlflow.spanInputs", "mlflow.spanOutputs", "mlflow.spanLogLevel", "mlflow.linkedPrompts"},
                f"Unexpected span attributes: {item.name}, {list(item.attributes)}")
        if "mlflow.linkedPrompts" in item.attributes:
            require(prompt_uri, f"Unexpected prompt association: {item.name}")
            name, version = prompt_uri.removeprefix("prompts:/").split("/")
            require(item.attributes["mlflow.linkedPrompts"] == [{"name": name, "version": version}],
                    f"Unexpected linked prompt metadata: {item.name}")
        if item is not root:
            require(item.parent_id == root.span_id and item.inputs is None and item.outputs is None
                    and root.start_time_ns <= item.start_time_ns < item.end_time_ns <= root.end_time_ns,
                    f"Unexpected child data or timestamps: {item.name}")
        boundaries.append({"name": item.name, "duration_ms": (item.end_time_ns - item.start_time_ns) / 1e6})
    return {"trace_id": trace_id, "stages": boundaries, "stored_payload_sha256": fingerprint(trace.to_dict()),
            "sanitized_application_payload_verified": True}


def verify_prompt_associations(client, experiment, run_id, trace_id, uri):
    """Read back native trace search and the persisted run-side prompt tag."""
    name, version = uri.removeprefix("prompts:/").split("/")
    matches = client.search_traces(
        locations=[experiment], filter_string=f'prompt = "{name}/{version}"',
        include_spans=False,
    )
    require(any(trace.info.trace_id == trace_id for trace in matches), "Native trace prompt association missing")
    tags = client.get_run(run_id).data.tags
    require({"name": name, "version": version} in json.loads(tags.get("mlflow.linkedPrompts", "[]")),
            "Native run prompt association missing")
