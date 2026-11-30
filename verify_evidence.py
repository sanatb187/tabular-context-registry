"""Verify portable cohort evidence without MLflow, the checkpoint or model inference."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from adult_inputs import context_template, load_study, reconstruct
from adult_scoring import compare_predictions, verify_recorded_scores
from adult_source import SOURCE
from cohort import verify_chunks
from context_registry import verify_manifest
from runtime import ROOT, digest, fingerprint, read, require
from smoke import STAGES
from tabicl_adapter import IDENTITY, OPTIONS

EVIDENCE = ROOT / "evidence"


def verify_trace(trace, arm, item, pin, execution):
    trace_id = item["trace_id"]
    require(trace["request_id"] == trace_id and trace["status"] == "OK" and
            str(trace["experiment_id"]) == execution["experiment_id"] and
            trace["metadata"] == {"mlflow.sourceRun": execution["run_id"]}, "Trace identity or source run differs")
    link, = trace["associations"]
    require(link["source_type"] == "trace" and link["source_id"] == trace_id and
            link["destination_type"] == "prompt_version" and
            link["destination_id"] == pin["uri"].removeprefix("prompts:/"), "Native trace prompt link differs")
    root, *children = map(json.loads, trace["spans"])
    require(root["name"] == trace["trace_name"] == "tabicl.adult_cohort" and root["parent_span_id"] is None and
            [child["name"] for child in children] == STAGES[:4], "Representative span structure differs")
    for span in [root, *children]:
        attrs = span["attributes"]
        require(set(attrs) <= {"mlflow.traceRequestId", "mlflow.spanType", "mlflow.spanInputs",
                               "mlflow.spanOutputs", "mlflow.spanLogLevel", "mlflow.linkedPrompts"} and
                json.loads(attrs["mlflow.traceRequestId"]) == trace_id and not span["events"] and not span["links"]
                and span["trace_id"] == root["trace_id"]
                and root["start_time_unix_nano"] <= span["start_time_unix_nano"] < span["end_time_unix_nano"]
                <= root["end_time_unix_nano"], "Unexpected exported span metadata")
    for child in children:
        require(child["parent_span_id"] == root["span_id"] and
                all(json.loads(child["attributes"].get(key, "null")) is None
                    for key in ("mlflow.spanInputs", "mlflow.spanOutputs")), "Unexpected child span payload")
    inputs = dict(arm=arm, context=pin, row_id=190, checkpoint_sha256=IDENTITY["sha256"],
                  execution_sha256=execution["execution_sha256"])
    require(json.loads(root["attributes"]["mlflow.spanInputs"]) == inputs and
            json.loads(root["attributes"]["mlflow.spanOutputs"]) ==
            {"probability_high_income": item["probability"]}, "Representative trace inputs or output differ")


def check_artifact(evidence, run, name):
    ref = run["artifacts"][name]
    require(ref["file"] == name and digest(evidence / name) == ref["sha256"], "Exported artifact checksum differs")


def verify_structure(evidence=EVIDENCE):
    study = read(ROOT / "inputs/study.json")
    contract, execution, result, index = (read(evidence / name) for name in
                                         ("contract.json", "execution.json", "results.json", "mlflow.json"))
    pins = {arm: context_template(study, arm)[1] for arm in "ABC"}
    expected = dict(mode="frozen-cohort", options=OPTIONS, checkpoint=IDENTITY, dtype="float32",
                    cohort_sha256=study["evaluation_sha256"], schema_sha256=study["schema_sha256"],
                    source_sha256=study["source_sha256"], design_sha256=fingerprint(study), pins=pins,
                    query_batch_size=1, repeats_per_context=1)
    require(all(contract[key] == value for key, value in expected.items()) and
            contract["row_id"] == execution["row_id"] == study["smoke_row_id"] == 190 and
            execution["calls"] == 1539 and execution["execution_sha256"] == fingerprint(contract) and
            result["bootstrap"] == study["bootstrap"] and result["material_difference"] == study["material_difference"],
            "Frozen execution identity differs")
    evaluation_ids = study["evaluation_ids"]
    require(fingerprint(evaluation_ids) == study["evaluation_sha256"] and evaluation_ids[0] == 190,
            "Cohort fingerprint differs")
    rows = verify_chunks(evidence, contract, execution, evaluation_ids)
    inference = execution["run_id"]
    exp = execution["experiment_id"]
    require(index["format_version"] == 1 and str(index["experiment"]["experiment_id"]) == exp == contract["experiment_id"]
            and set(result["scoring"]) == set(index["traces"]) == set(execution["contexts"]) ==
            set(index["prompts"]) == set(pins), "Export coverage differs")
    require(len(index["runs"]) == 4 and set(index["runs"]) == {inference} |
            {entry["run_id"] for entry in result["scoring"].values()} and
            len({entry["request_id"] for entry in index["traces"].values()}) == 3, "Run or trace count differs")
    for run_id, run in index["runs"].items():
        require(run["run_uuid"] == run_id and run["status"] == "FINISHED" and str(run["experiment_id"]) == exp,
                "Archived run lineage differs")
    primary = index["runs"][inference]
    require(primary["tags"]["execution_sha256"] == fingerprint(contract) and
            primary["tags"]["prediction_sha256"] == digest(evidence / "execution.json"), "Inference tags differ")
    for name in ("contract.json", "execution.json"):
        check_artifact(evidence, primary, name)

    for arm, pin in pins.items():
        uri = pin["uri"]
        name, version = uri.removeprefix("prompts:/").split("/")
        linked = {"name": name, "version": version}
        require(index["prompts"][arm] == dict(uri=uri, template=f"inputs/prompts/{name}.json",
                                              pin=f"inputs/pins/{name}.json") and
                linked in json.loads(primary["tags"]["mlflow.linkedPrompts"]), "Registered context lineage differs")
        item = execution["contexts"][arm]
        repeat = item["repeat"]
        require(item["context"] == pin and item["released"] and item["probability"] == rows[arm][0]["probability"] and
                repeat["row_id"] == 190 and 0 <= repeat["probability"] <= 1 and
                repeat["absolute_difference"] == abs(repeat["probability"] - item["probability"]),
                "Repeat or release evidence differs")
        verify_trace(index["traces"][arm], arm, item, pin, execution)
        entry = result["scoring"][arm]
        run = index["runs"][entry["run_id"]]
        filename = f"scored-{arm}.json"
        scored = read(evidence / filename)
        require([{k: row[k] for k in ("id", "probability")} for row in scored] == rows[arm],
                "Consolidated predictions differ from chunks")
        expected_params = dict(context_manifest_sha256=pin["manifest_sha256"],
                               context_content_sha256=pin["content_sha256"], checkpoint_sha256=IDENTITY["sha256"],
                               evaluation_sha256=study["evaluation_sha256"], prediction_sha256=digest(evidence / filename),
                               execution_sha256=execution["execution_sha256"])
        require(run["metrics"] == entry["metrics"] and run["params"] == entry["fingerprints"] == expected_params
                and run["tags"]["context_uri"] == uri and run["tags"]["inference_run"] == inference and
                json.loads(run["tags"]["mlflow.linkedPrompts"]) == [linked], "Scoring lineage differs")
        dataset, = run["datasets"]
        require(dataset["digest"] == study["evaluation_sha256"][:32] and
                dataset["name"] == "openml-1590-v2-frozen-confirmation", "Scoring cohort lineage differs")
        check_artifact(evidence, run, filename)
    return rows, result


def sensitivity(probabilities, threshold):
    from itertools import combinations

    pairs = {}
    for a, b in combinations(probabilities, 2):
        values = np.abs(probabilities[b] - probabilities[a])
        count = int(np.count_nonzero(values >= threshold))
        pairs[f"{b}-{a}"] = dict(max_abs=float(values.max()), median_abs=float(np.median(values)),
                                pearson=float(np.corrcoef(probabilities[b], probabilities[a])[0, 1]),
                                material_count=count, material_fraction=count / len(values))
    return pairs


def verify_evidence(dataset, *, bootstrap=False):
    rows, result = verify_structure()
    study, lines, split, _ = load_study(dataset)
    for arm in rows:
        template, pin = context_template(study, arm)
        _, labels = reconstruct(study, arm, lines, split, pin, verify_manifest(template, pin["uri"], pin))
        verify_recorded_scores(read(EVIDENCE / f"scored-{arm}.json"), lines,
                               result["scoring"][arm]["metrics"], float(labels.mean()))
    probabilities = {arm: np.array([row["probability"] for row in values]) for arm, values in rows.items()}
    pairs = sensitivity(probabilities, study["material_difference"]["absolute_probability_gte"])
    require(set(result["pairs"]) == set(pairs), "Sensitivity coverage differs")
    for pair, metrics in pairs.items():
        require(all(math.isclose(value, result["pairs"][pair]["sensitivity"][name], rel_tol=1e-12)
                    for name, value in metrics.items()), "Sensitivity differs from frozen results")
    if bootstrap:
        from adult_source import label

        labels = np.array([label(lines[idx]) for idx in study["evaluation_ids"]])
        _, recomputed = compare_predictions(labels, probabilities, study)
        for pair, value in recomputed.items():
            for metric, interval in value["metrics"].items():
                original = result["pairs"][pair]["metrics"][metric]
                require(math.isclose(interval["delta"], original["delta"], abs_tol=1e-12) and
                        np.allclose(interval["interval95"], original["interval95"], atol=1e-12, rtol=0),
                        "Bootstrap interval differs from frozen results")
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=SOURCE)
    parser.add_argument("--bootstrap", action="store_true", help="Recompute all 2,000 bootstrap draws")
    args = parser.parse_args()
    print(json.dumps(verify_evidence(args.dataset, bootstrap=args.bootstrap), indent=2))
