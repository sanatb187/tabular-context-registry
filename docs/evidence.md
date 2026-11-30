# Portable cohort evidence

The export covers experiment 1 in the original frozen-cohort store, one inference
run and three scoring runs. Original experiment, run, prompt, trace and association
IDs are retained as provenance. The separate smoke store is outside the export.

- `inputs/` holds the exact registered manifest templates and independent pins,
  verified against the read-only registry at export, plus the frozen split and study.
- `evidence/contract.json`, `execution.json`, `results.json`, `chunks/`, and
  `scored-{A,B,C}.json` are byte-for-byte copies. They retain the execution
  configuration, 48 chunks, consolidated predictions, evaluation labels,
  resource observations, exact row-190 repeats, scores, and paired intervals.
- `evidence/mlflow.json` is a reviewed export with three genuine trace span payloads,
  native prompt-version associations, source-run metadata, four run records, cohort
  lineage, and artifact hashes. It omits user IDs, machine paths, dataset profiles,
  and the raw tracking store. References in the index are relative.
- `INPUTS.sha256` and `EVIDENCE.sha256` protect the frozen inputs and export.
  A separate private preservation inventory covers both original run stores.

Training and evaluation feature values can be reconstructed from the exact
OpenML Adult ARFF and its source ordinals. The public candidate omits the ARFF
and retains row IDs and outcome labels needed for independent scoring.
The trace roots contain fingerprints and probabilities. Raw model inputs are absent.

The verifier checks exact context reconstruction, source labels, prediction and
artifact integrity, point metric calculations, trace payloads, and native associations.
With `--bootstrap`, it also reruns the deterministic paired resampling calculation
on stored predictions. The live-store `cohort.py verify` command checks source
labels, point metrics, artifacts, and MLflow lineage. Use
`verify_evidence.py --bootstrap` to recompute and check the archived paired
intervals. The export is a historical record and cannot serve the original
MLflow UI.
