"""Execute exactly one pinned TabICLv2 CPU prediction per Adult context."""

import argparse
from contextlib import chdir
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

from adult_inputs import context_template, load_study, reconstruct
from context_registry import load_manifest, verify_manifest
from resources import INTERVAL, MAX_RSS, MAX_SWAP_STEP, MIN_AVAILABLE, START_AVAILABLE, ResourceWatch
from runtime import ROOT, atomic, digest, fingerprint, read, require
from tabicl_adapter import IDENTITY, OPTIONS, make_classifier, positive_probability, release_refs, verify_checkpoint
from tracking import configure_local_tracing, inspect_stored, span, verify_prompt_associations

ROOT_SPAN = "tabicl.adult_smoke"
STAGES = ["resolve_and_verify_context", "reconstruct_ordered_context", "fit_and_prepare_cache",
          "execute_inference", "release_context"]


def release(estimator_refs, start, watch):
    gc.collect()
    elapsed = perf_counter() - start
    require(all(item() is None for item in estimator_refs), "Estimator, model or KV cache survived release")
    return elapsed, watch.sample()[1]


def validate_output(output):
    protected = [ROOT / "inputs", ROOT / "evidence"]
    require(not any(output.resolve().is_relative_to(path.resolve()) for path in protected),
            "Output must not overlap frozen inputs or exported evidence")
    require(not output.exists(), "Output must be a new directory")


def execute(dataset, checkpoint, output, *, cohort=False):
    import psutil

    validate_output(output)
    required_available = 4 * 2**30 if cohort else START_AVAILABLE
    require(psutil.virtual_memory().available >= required_available, "Insufficient available RAM before execution")
    study, lines, split, query = load_study(dataset, cohort=cohort)
    templates = {arm: context_template(study, arm) for arm in study["contexts"]}
    for arm, (template, pin) in templates.items():
        reconstruct(study, arm, lines, split, pin, verify_manifest(template, pin["uri"], pin))
    verify_checkpoint(checkpoint)
    distribution = importlib.metadata.distribution("tabicl")
    direct = json.loads(distribution.read_text("direct_url.json"))
    require(distribution.version == IDENTITY["package_version"] and
            direct["vcs_info"]["commit_id"] == IDENTITY["source_commit"], "TabICL source pin differs")
    output.mkdir(parents=True, exist_ok=False)
    if cohort:
        (output / "chunks").mkdir()
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"

    import mlflow
    import torch
    from tabicl import TabICLClassifier

    torch.set_num_threads(4)
    torch.manual_seed(42)
    uri = "sqlite:///" + str(output / "mlflow.db")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = mlflow.MlflowClient()
    title = "Adult TabICLv2 frozen cohort" if cohort else "Adult TabICLv2 row 190"
    root_span = "tabicl.adult_cohort" if cohort else ROOT_SPAN
    experiment = client.create_experiment(title,
                                          artifact_location=(output / "artifacts").as_uri())
    configure_local_tracing(mlflow, experiment)
    pins = {}
    for arm, (template, pin) in templates.items():
        name = pin["uri"].split("/")[1]
        require(mlflow.genai.register_prompt(name, template).uri == pin["uri"], "Prompt version differs")
        pins[arm] = pin
    contract = dict(checkpoint=IDENTITY, options=OPTIONS, softmax_temperature=0.9, dtype="float32",
                    torch_threads=4, python=platform.python_version(), platform=platform.platform(),
                    versions={name: importlib.metadata.version(name) for name in
                              ("tabicl", "torch", "numpy", "pandas", "scikit-learn", "mlflow")},
                    row_id=int(query.index[0]), pins=pins, cohort_sha256=study["evaluation_sha256"],
                    schema_sha256=study["schema_sha256"],
                    safety=dict(start_available=required_available, minimum_available=MIN_AVAILABLE,
                                maximum_rss=MAX_RSS, maximum_swap_step=MAX_SWAP_STEP,
                                consecutive_swap_samples=2, poll_seconds=INTERVAL))
    if cohort:
        contract.update(mode="frozen-cohort", experiment_id=experiment,
                        design_sha256=fingerprint(study), source_sha256=study["source_sha256"],
                        query_batch_size=1, repeats_per_context=1)
    execution_sha = fingerprint(contract)
    atomic(output / "contract.json", contract)
    predictions = {}
    calls = 0
    execution_start = perf_counter()
    with mlflow.start_run(experiment_id=experiment, run_name=title,
                          tags={"execution_sha256": fingerprint(contract)}) as run:
        run_id = run.info.run_id
        with ResourceWatch() as watch:
            for arm, pin in pins.items():
                times = {}
                trace_inputs = dict(arm=arm, context=pin, row_id=contract["row_id"],
                                    checkpoint_sha256=IDENTITY["sha256"], execution_sha256=fingerprint(contract))
                with span(mlflow, root_span, run_id=run_id) as trace:
                    trace.set_inputs(trace_inputs)
                    with span(mlflow, STAGES[0]):
                        manifest = load_manifest(mlflow, pin["uri"], pin)
                    with span(mlflow, STAGES[1]):
                        x, y = reconstruct(study, arm, lines, split, pin, manifest)
                    with span(mlflow, STAGES[2]):
                        estimator = make_classifier(TabICLClassifier, checkpoint, times)
                        before, _ = watch.sample()
                        print(f"{arm}: available before fit and checkpoint load: {before:,} bytes", flush=True)
                        require(before >= required_available, "Insufficient available RAM before checkpoint load")
                        start = perf_counter()
                        estimator.fit(x, y)
                        times["fit_seconds"] = perf_counter() - start
                        require(estimator.device_.type == "cpu" and all(
                            p.device.type == "cpu" and p.dtype == torch.float32 for p in estimator.model_.parameters()),
                            "Model parameters are not CPU float32")
                        refs = release_refs(estimator)
                    with span(mlflow, STAGES[3]):
                        start = perf_counter()
                        values = estimator.predict_proba(query.iloc[:1])
                        times["predict_seconds"] = perf_counter() - start
                        calls += 1
                        probability = positive_probability(estimator.classes_, values)
                    trace_outputs = {"probability_high_income": probability}
                    trace.set_outputs(trace_outputs)
                    if not cohort:
                        with span(mlflow, STAGES[4]):
                            rss_before = watch.sample()[1]
                            start = perf_counter()
                            del estimator
                            times["release_seconds"], rss_after = release(refs, start, watch)
                if cohort:
                    batch = [dict(id=int(query.index[0]), probability=probability)]
                    predict_total = times["predict_seconds"]
                    for offset in range(0, len(query), 32):
                        for position in range(offset + len(batch), min(offset + 32, len(query))):
                            start = perf_counter()
                            value = estimator.predict_proba(query.iloc[position:position + 1])
                            predict_total += perf_counter() - start
                            calls += 1
                            batch.append(dict(id=int(query.index[position]),
                                              probability=positive_probability(estimator.classes_, value)))
                        body = dict(arm=arm, run_id=run_id, context=pin, checkpoint_sha256=IDENTITY["sha256"],
                                    execution_sha256=execution_sha, records=batch)
                        atomic(output / "chunks" / f"{arm}-{offset:03}.json",
                               dict(body=body, sha256=fingerprint(body)))
                        batch = []
                    start = perf_counter()
                    repeat = positive_probability(estimator.classes_, estimator.predict_proba(query.iloc[:1]))
                    times["repeat_seconds"] = perf_counter() - start
                    times["cohort_predict_seconds"] = predict_total
                    calls += 1
                    rss_before = watch.sample()[1]
                    start = perf_counter()
                    del estimator
                    times["release_seconds"], rss_after = release(refs, start, watch)
                    print(f"{arm}: 512 cohort predictions and one repeat complete", flush=True)
                mlflow.flush_trace_async_logging()
                name, version = pin["uri"].removeprefix("prompts:/").split("/")
                client.link_prompt_versions_to_trace([client.get_prompt_version(name, version)], trace.trace_id)
                client.link_prompt_version_to_run(run_id, pin["uri"])
                predictions[arm] = dict(probability=probability, context=pin, trace_id=trace.trace_id, timings=times,
                                        available_before_fit=before, rss_before_release=rss_before,
                                        rss_after_release=rss_after, released=True)
                if cohort:
                    predictions[arm]["repeat"] = dict(row_id=contract["row_id"], probability=repeat,
                                                       absolute_difference=abs(repeat - probability))
        require(calls == (1539 if cohort else 3) and set(predictions) == {"A", "B", "C"}, "Unexpected prediction call count")
        artifact = dict(run_id=run_id, experiment_id=experiment, row_id=190, calls=calls, contexts=predictions,
                        execution_sha256=fingerprint(contract), resources=dict(
                            peak_rss=watch.peak_rss, minimum_available=watch.minimum_available,
                            maximum_swap_increase=watch.max_swap_step, samples=watch.samples))
        result_file = "execution.json" if cohort else "predictions.json"
        if cohort:
            artifact["chunk_sha256"] = {path.name: digest(path) for path in sorted((output / "chunks").glob("*.json"))}
            artifact["wall_seconds"] = perf_counter() - execution_start
        atomic(output / result_file, artifact)
        for path in ("contract.json", result_file):
            mlflow.log_artifact(str(output / path))
        mlflow.set_tag("prediction_sha256", digest(output / result_file))
    if not cohort:
        verify(output)
    print(json.dumps(artifact, indent=2))


def verify(output):
    contract = read(output / "contract.json")
    report = read(output / "predictions.json")
    study = read(ROOT / "inputs/study.json")
    frozen_pins = {arm: context_template(study, arm)[1] for arm in study["contexts"]}
    require(contract["checkpoint"] == IDENTITY and contract["options"] == OPTIONS
            and contract["row_id"] == report["row_id"] == study["smoke_row_id"] == 190 and report["calls"] == 3
            and set(report["contexts"]) == set(contract["pins"]) == {"A", "B", "C"}
            and fingerprint(contract) == report["execution_sha256"], "Execution identity differs")
    require(contract["pins"] == frozen_pins, "Context pins differ from frozen inputs")
    require(contract["schema_sha256"] == study["schema_sha256"] == fingerprint(study["ordered_schema"]),
            "Feature schema differs from frozen inputs")
    require(contract["cohort_sha256"] == study["evaluation_sha256"] == fingerprint(study["evaluation_ids"]),
            "Evaluation cohort differs from frozen inputs")
    database = output / "mlflow.db"
    require(database.is_file(), "Missing smoke tracking database")
    import mlflow

    uri = f"sqlite:///{database.as_uri()}?mode=ro&uri=true"
    # MLflow can create a literal file: directory when parsing SQLite URIs.
    with TemporaryDirectory() as temporary, chdir(temporary):
        mlflow.set_tracking_uri(uri)
        mlflow.set_registry_uri(uri)
        client = mlflow.MlflowClient()
        run_id, experiment = report["run_id"], report["experiment_id"]
        run = client.get_run(run_id)
        require(run.info.status == "FINISHED" and run.info.experiment_id == experiment
                and run.data.tags["execution_sha256"] == fingerprint(contract)
                and run.data.tags["prediction_sha256"] == digest(output / "predictions.json"), "MLflow run differs")
        for name in ("contract.json", "predictions.json"):
            require(digest(Path(client.download_artifacts(run_id, name))) == digest(output / name),
                    "MLflow artifact differs")
        trace_ids = {trace.info.trace_id for trace in client.search_traces(locations=[experiment], run_id=run_id)}
        require(trace_ids == {item["trace_id"] for item in report["contexts"].values()} and len(trace_ids) == 3,
                "MLflow trace coverage differs")
        for arm, item in report["contexts"].items():
            pin = frozen_pins[arm]
            probability = item["probability"]
            load_manifest(mlflow, pin["uri"], pin)
            require(item["context"] == pin and 0 <= probability <= 1 and item["released"], "Prediction evidence differs")
            inspect_stored(mlflow, run_id, item["trace_id"],
                           dict(arm=arm, context=pin, row_id=190, checkpoint_sha256=IDENTITY["sha256"],
                                execution_sha256=fingerprint(contract)),
                           {"probability_high_income": probability}, STAGES, root_name=ROOT_SPAN)
            verify_prompt_associations(client, experiment, run_id, item["trace_id"], pin["uri"])
    print("Verified MLflow artifacts, three genuine traces and native associations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify(args.output.resolve())
    else:
        require(args.dataset is not None and args.checkpoint is not None, "Provide --dataset and --checkpoint")
        execute(args.dataset.resolve(), args.checkpoint.resolve(), args.output.resolve())
