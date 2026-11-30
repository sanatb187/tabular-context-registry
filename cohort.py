"""Execute, verify or score the previously frozen Adult cohort."""

import argparse
from contextlib import chdir, contextmanager
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from adult_inputs import context_template, load_study, reconstruct
from adult_scoring import compare_predictions, verify_recorded_scores
from adult_source import label
from context_registry import load_manifest
from runtime import atomic, digest, fingerprint, read, require
from smoke import STAGES, execute
from tabicl_adapter import IDENTITY, OPTIONS
from tracking import inspect_stored, verify_prompt_associations


@contextmanager
def tracking(output, *, readonly):
    import mlflow

    database = output / "mlflow.db"
    require(database.is_file(), "Missing cohort tracking database")
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    # Isolate any directory MLflow generates while parsing the read-only SQLite URI.
    with TemporaryDirectory() as temporary, chdir(temporary):
        uri = (f"sqlite:///{database.as_uri()}?mode=ro&uri=true" if readonly
               else "sqlite:///" + str(database))
        mlflow.set_tracking_uri(uri)
        mlflow.set_registry_uri(uri)
        yield mlflow, mlflow.MlflowClient()


def verify_chunks(output, contract, report, ids):
    expected = {f"{arm}-{start:03}.json" for arm in "ABC" for start in range(0, len(ids), 32)}
    require(len(ids) == len(set(ids)) == 512 and
            {p.name for p in (output / "chunks").iterdir()} == set(report["chunk_sha256"]) == expected,
            "Invalid chunk coverage")
    result = {}
    execution = fingerprint(contract)
    for arm in "ABC":
        rows = []
        for start in range(0, len(ids), 32):
            path = output / "chunks" / f"{arm}-{start:03}.json"
            require(digest(path) == report["chunk_sha256"][path.name], "Chunk differs from execution inventory")
            ref = read(path)
            body = ref["body"]
            predictions = body["records"]
            expected_body = dict(arm=arm, run_id=report["run_id"], context=contract["pins"][arm],
                                 checkpoint_sha256=IDENTITY["sha256"], execution_sha256=execution,
                                 records=predictions)
            require(body == expected_body and ref["sha256"] == fingerprint(body), "Invalid chunk identity or checksum")
            require([row["id"] for row in predictions] == ids[start:start + 32] and
                    all(set(row) == {"id", "probability"} and math.isfinite(row["probability"]) and
                        0 <= row["probability"] <= 1 for row in predictions), "Invalid chunk rows or probabilities")
            rows.extend(predictions)
        result[arm] = rows
    return result


def verify_execution(mlflow, client, output, study, lines, split):
    contract, report = (read(output / name) for name in ("contract.json", "execution.json"))
    pins = {arm: context_template(study, arm)[1] for arm in "ABC"}
    check = dict(mode="frozen-cohort", options=OPTIONS, checkpoint=IDENTITY, dtype="float32",
                 cohort_sha256=study["evaluation_sha256"], schema_sha256=study["schema_sha256"],
                 source_sha256=study["source_sha256"], design_sha256=fingerprint(study), pins=pins,
                 query_batch_size=1, repeats_per_context=1)
    require(all(contract[key] == value for key, value in check.items()) and
            contract["row_id"] == report["row_id"] == study["smoke_row_id"] == 190 and
            report["calls"] == 1539 and report["execution_sha256"] == fingerprint(contract),
            "Cohort execution contract differs")
    rows = verify_chunks(output, contract, report, study["evaluation_ids"])
    rid, exp = report["run_id"], report["experiment_id"]
    run = client.get_run(rid)
    require(run.info.experiment_id == exp == contract["experiment_id"] and run.info.status == "FINISHED" and
            run.data.tags.get("execution_sha256") == fingerprint(contract) and
            run.data.tags.get("prediction_sha256") == digest(output / "execution.json"), "Inference run lineage differs")
    for name in ("contract.json", "execution.json"):
        require(digest(Path(client.download_artifacts(rid, name))) == digest(output / name), "Inference artifact differs")
    trace_ids = {trace.info.trace_id for trace in client.search_traces(locations=[exp], run_id=rid)}
    require(set(report["contexts"]) == set(pins) and len(trace_ids) == 3 and
            trace_ids == {item["trace_id"] for item in report["contexts"].values()}, "Trace coverage differs")
    for arm, pin in pins.items():
        manifest = load_manifest(mlflow, pin["uri"], pin)
        reconstruct(study, arm, lines, split, pin, manifest)
        item = report["contexts"][arm]
        probability = rows[arm][0]["probability"]
        repeat = item["repeat"]
        require(item["context"] == pin and item["released"] and item["probability"] == probability and
                repeat["row_id"] == 190 and 0 <= repeat["probability"] <= 1 and
                repeat["absolute_difference"] == abs(repeat["probability"] - probability), "Repeat or release evidence differs")
        inspect_stored(mlflow, rid, item["trace_id"],
                       dict(arm=arm, context=pin, row_id=190, checkpoint_sha256=IDENTITY["sha256"],
                            execution_sha256=fingerprint(contract)),
                       {"probability_high_income": probability}, STAGES[:4], root_name="tabicl.adult_cohort")
        verify_prompt_associations(client, exp, rid, item["trace_id"], pin["uri"])
    print("Verified 48 chunks, 1,536 ordered probabilities, repeats and three genuine traces", flush=True)
    return rows, contract, report


def score(mlflow, client, output, study, lines, rows, contract, execution):
    import numpy as np
    import pandas as pd

    start = perf_counter()
    ids = study["evaluation_ids"]
    labels = np.array([label(lines[row_id]) for row_id in ids])
    probabilities = {arm: np.array([row["probability"] for row in records]) for arm, records in rows.items()}
    points, pairs = compare_predictions(labels, probabilities, study)
    cohort = mlflow.data.from_pandas(pd.DataFrame({"row_id": ids}),
        source="https://openml.org/data/v1/download/1595261/adult.arff",
        name="openml-1590-v2-frozen-confirmation", digest=study["evaluation_sha256"][:32])
    scoring = {}
    for arm, values in rows.items():
        pin = contract["pins"][arm]
        path = output / f"scored-{arm}.json"
        scored = [{**row, "label": int(y)} for row, y in zip(values, labels, strict=True)]
        prevalence = study["contexts"][arm]["positive"] / 250
        recorded = dict(points[arm], context_prevalence=prevalence)
        verify_recorded_scores(scored, lines, recorded, prevalence)
        atomic(path, scored)
        hashes = dict(context_manifest_sha256=pin["manifest_sha256"], context_content_sha256=pin["content_sha256"],
                      checkpoint_sha256=IDENTITY["sha256"], evaluation_sha256=study["evaluation_sha256"],
                      prediction_sha256=digest(path), execution_sha256=fingerprint(contract))
        with mlflow.start_run(experiment_id=execution["experiment_id"], run_name=f"Frozen cohort scoring {arm}",
                              tags={"context_uri": pin["uri"], "inference_run": execution["run_id"]}) as run:
            rid = run.info.run_id
            client.link_prompt_version_to_run(rid, pin["uri"])
            mlflow.log_input(cohort, context="evaluation")
            mlflow.log_params(hashes)
            mlflow.log_metrics(recorded)
            mlflow.log_artifact(str(path))
        scoring[arm] = dict(run_id=rid, metrics=recorded, fingerprints=hashes)
    atomic(output / "results.json", dict(scoring=scoring, pairs=pairs, bootstrap=study["bootstrap"],
                                          material_difference=study["material_difference"],
                                          scoring_seconds=perf_counter() - start))


def verify_scoring(client, output, study, lines, rows, contract, execution):
    report = read(output / "results.json")
    require(set(report["scoring"]) == {"A", "B", "C"} and
            len({entry["run_id"] for entry in report["scoring"].values()}) == 3, "Scoring coverage differs")
    for arm, entry in report["scoring"].items():
        path = output / f"scored-{arm}.json"
        scored = read(path)
        require([{key: row[key] for key in ("id", "probability")} for row in scored] == rows[arm],
                "Scored predictions differ from verified chunks")
        verify_recorded_scores(scored, lines, entry["metrics"], study["contexts"][arm]["positive"] / 250)
        run = client.get_run(entry["run_id"])
        pin = contract["pins"][arm]
        name, version = pin["uri"].removeprefix("prompts:/").split("/")
        require(run.info.status == "FINISHED" and run.info.experiment_id == execution["experiment_id"]
                and run.data.metrics == entry["metrics"] and run.data.params == entry["fingerprints"]
                and run.data.tags["inference_run"] == execution["run_id"]
                and run.data.tags["context_uri"] == pin["uri"]
                and json.loads(run.data.tags["mlflow.linkedPrompts"]) == [{"name": name, "version": version}],
                "Scoring metadata or native prompt association differs")
        dataset_input, = run.inputs.dataset_inputs
        require(dataset_input.dataset.digest == study["evaluation_sha256"][:32] and
                dataset_input.dataset.name == "openml-1590-v2-frozen-confirmation", "Scoring dataset lineage differs")
        require(digest(Path(client.download_artifacts(run.info.run_id, path.name))) ==
                digest(path) == entry["fingerprints"]["prediction_sha256"], "Scoring artifact checksum differs")
    print("Verified three scoring runs, source labels, independent point metrics, cohort lineage and artifacts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["execute", "score", "verify"])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset, output = args.dataset.resolve(), args.output.resolve()
    if args.action == "execute":
        require(args.checkpoint is not None, "Checkpoint required")
        execute(dataset, args.checkpoint.resolve(), output, cohort=True)
        return
    study, lines, split, _ = load_study(dataset)
    with tracking(output, readonly=True) as (mlflow, client):
        rows, contract, execution = verify_execution(mlflow, client, output, study, lines, split)
        if args.action == "verify":
            verify_scoring(client, output, study, lines, rows, contract, execution)
            return
    require(not any((output / name).exists() for name in
                    ["results.json", "scored-A.json", "scored-B.json", "scored-C.json"]),
            "Existing scoring artifacts require inspection")
    with tracking(output, readonly=False) as (mlflow, client):
        score(mlflow, client, output, study, lines, rows, contract, execution)
    with tracking(output, readonly=True) as (_, client):
        verify_scoring(client, output, study, lines, rows, contract, execution)


if __name__ == "__main__":
    main()
