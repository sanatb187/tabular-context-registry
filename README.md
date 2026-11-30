# Context Registry for Tabular Foundation Models

Tabular foundation models introduce a new dependency into the ML lifecycle: the labeled examples supplied at inference time.

Through in-context learning (ICL), models like TabICLv2 can make predictions on tabular data without updating their pretrained weights. Change the examples, however, and the predictions can change — even when the model and query remain identical.

This project explores how to manage that dependency using MLflow. It implements a Context Registry for versioning, reconstructing, verifying, and evaluating labeled inference contexts, with native MLflow tracing to connect each prediction to the context that produced it.

![Three Adult Income contexts give TabICLv2 probabilities of 62.19%, 78.89%, and 65.77% for the same row.](docs/figures/context-to-prediction.png)

## What changed when we changed the context

We evaluated three frozen contexts of 250 labeled examples against a previously
frozen cohort of 512 Adult Income observations. Each context used the same
checkpoint, ordered feature schema, and inference settings. A and B were
label-blind samples, and C was prevalence-stratified.

Depending on the pair, **42.58%–55.08%** of the 512 predictions changed by at least
five percentage points. **Contexts B and C had identical class balance**, with
60 positives and 190 negatives each. Their predicted probabilities differed by
at least five points on 218 observations. For row 190, B predicted **78.89%**
and C predicted **65.77%**. Each context’s
one extra call for row 190 reproduced its own first probability exactly while
that context’s cache was still active.

![Share of predictions changing by at least five percentage points for each context pair.](docs/figures/context-sensitivity.png)

| Context | ROC-AUC | Average precision | Brier score | Log loss |
| --- | ---: | ---: | ---: | ---: |
| A | 0.8623 | 0.7077 | 0.1446 | 0.4631 |
| B | 0.8818 | 0.7399 | 0.1238 | 0.3807 |
| C | 0.8784 | 0.6993 | 0.1292 | 0.3971 |

ROC-AUC ranged from **0.8623 to 0.8818**. The main finding is prediction sensitivity
for these three contexts. The metric values describe these samples and this
cohort. The [recorded results](evidence/results.json) include paired differences
and 95% bootstrap intervals.

[![MLflow scoring-run comparison with expanded fingerprint parameters and point metrics.](docs/figures/mlflow-scoring-run-comparison.png)](docs/figures/mlflow-scoring-run-comparison.png)

## How the registry works

```mermaid
flowchart LR
    M["Version 1 of each registered manifest"] --> C["Verify and rebuild ordered context"]
    P["Independent pins and Adult source"] --> C
    C --> I["TabICLv2 inference with KV cache"]
    Q["Frozen evaluation cohort"] --> I
    F["Recorded inference configuration"] --> I
    I --> T["Native MLflow traces and prompt links"]
    I --> E["Prediction chunks and matched scoring"]
    T --> V["Offline evidence verification"]
    E --> V
```

MLflow provides the Prompt Registry, numbered prompt versions, native trace and
run associations, and the UI for comparing runs. Here, a prompt template is a
JSON context manifest. A, B, and C are independently registered manifests, each
at version 1. The project pins the manifest bytes and the ordered context
content independently, then rebuilds and verifies typed features and labels
from source row ordinals.

The runner fits one context at a time to prepare TabICLv2’s KV cache, predicts
one query at a time, and releases the estimator, model, and cache before
moving to the next context. The project checks row alignment, scores all three
contexts on the same labels, and verifies the stored artifacts and lineage
independently. The execution contract records the checkpoint, device, numerical
precision, and inference options so comparisons can establish which settings
were held fixed and later runs can reproduce them. Representative traces link
the contract and context fingerprints to the recorded probabilities.

[![Native MLflow trace comparison showing three independently registered manifests at version 1 and their probabilities for row 190.](docs/figures/mlflow-three-context-trace-comparison.png)](docs/figures/mlflow-three-context-trace-comparison.png)

The [MLflow walkthrough](docs/mlflow-demo.md) follows Context B from its inference
stages and native prompt link to its registered manifest. The
[portable evidence notes](docs/evidence.md) describe what the export contains.

## Repository structure

- [`inputs/`](inputs/study.json) holds the frozen study, context manifests, and independent pins.
- [`evidence/`](evidence/results.json) holds the portable predictions, scores, and trace lineage.
- [`docs/`](docs/evidence.md) contains the walkthroughs and publication figures.
- Root Python scripts run, verify, and visualize the experiment. [`tests/`](tests/test_integrity.py) covers the non-inference checks.

## Reproduce the checks

### Verify the historical run and regenerate figures

From the repository root with Python 3.12, install the verification dependencies
and download the exact OpenML Adult 1590 v2 ARFF. The download is the only data
retrieval step. The verifier checks the ARFF against its pinned MD5 and SHA-256
before reading labels or reconstructing contexts.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-verify.txt

curl --fail --location --retry 2 https://openml.org/data/v1/download/1595261/adult.arff \
  --output inputs/adult.arff
shasum -a 256 -c INPUTS.sha256
shasum -a 256 -c EVIDENCE.sha256

.venv/bin/python -B verify_evidence.py --dataset inputs/adult.arff --bootstrap
.venv/bin/python -B -m unittest discover -s tests -v
figure_dir="$(mktemp -d "${TMPDIR:-/tmp}/context-registry-figures.XXXXXX")"
.venv/bin/python -B plot_context_prediction.py --output-dir "$figure_dir"
.venv/bin/python -B plot_sensitivity.py --dataset inputs/adult.arff \
  --output "$figure_dir/context-sensitivity.png"
printf 'Figures written to %s\n' "$figure_dir"
```

Verification runs offline without MLflow, a model checkpoint, or inference.
It checks the archived predictions and trace lineage, reconstructs contexts,
independently checks source labels and point metrics, and recomputes the
2,000 paired bootstrap draws. The plotting commands write PNG and SVG
files to a scratch directory.

Push and pull request CI runs checksums, unit tests, and a model-free synthetic
MLflow SQLite association test without downloading Adult or installing TabICL.
To run the SQLite test locally, install `mlflow==3.17.2` alongside the verification
dependencies. The manually triggered **Full dataset-backed evidence verification**
workflow retrieves Adult and runs the complete verifier, including the bootstrap.

### Run the three-prediction smoke demo and open MLflow

Install the separate inference environment and save the
[pinned checkpoint](https://huggingface.co/jingang/TabICL/blob/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-classifier-v2-20260212.ckpt)
as `checkpoints/tabicl-classifier-v2-20260212.ckpt`. The smoke runner checks
its size and SHA-256 before loading. Use a new output directory for each run.

```sh
python3.12 -m venv .venv-inference
.venv-inference/bin/python -m pip install -r requirements-resolved.txt
mkdir -p checkpoints
# Save the checkpoint at the path above before running the next command.
.venv-inference/bin/python -B smoke.py \
  --dataset inputs/adult.arff \
  --checkpoint checkpoints/tabicl-classifier-v2-20260212.ckpt \
  --output runs/new-smoke
.venv-inference/bin/python -B smoke.py --verify-only --output runs/new-smoke

repo="$(pwd)"
mkdir -p runs/mlflow-ui
(
  cd runs/mlflow-ui
  MLFLOW_DISABLE_TELEMETRY=true "$repo/.venv-inference/bin/mlflow" server \
    --backend-store-uri "sqlite:///file:$repo/runs/new-smoke/mlflow.db?mode=ro&uri=true" \
    --host 127.0.0.1 --port 5051 --workers 1 --no-serve-artifacts
)
```

Open [the local MLflow UI](http://127.0.0.1:5051) and select **Adult TabICLv2 row 190**.
This demo runs one prediction per context and records three traces. The historical
cohort screenshots came from the original store, which is outside the
[publication inventory](PUBLICATION.allowlist).

## Limitations and licensing

The evaluation reused a frozen cohort and three specific context samples.
The class-stratified paired bootstrap resamples evaluation observations with
the contexts held fixed. Its intervals are conditional on the frozen cohort
and contexts, so they provide no estimate of variation across newly sampled
contexts. Repeatability was checked once per context on row 190 with an active
cache. These results alone cannot rank the selection policies generally.

The original run used Python 3.12.13 and TabICLv2 2.2.0 on an Apple M3 with
16 GiB unified memory. It used CPU float32, four Torch threads, one estimator,
a KV cache, and one query per call. The smoke run requires 3 GiB free before
loading, and the cohort run requires 4 GiB. Both monitor available memory,
process RSS, and swap during execution.

The public Adult data includes sensitive demographic features such as race
and sex. Exported row ordinals can be linked back to the public source dataset.
The experiment did not evaluate subgroup performance or deployment suitability.

The original project implementation is copyright 2026 Sanat Bhargava and
licensed under [Apache-2.0](LICENSE). Adult is attributed to Barry Becker and
Ronny Kohavi under CC BY 4.0, including Adult-derived row identifiers and
labels in the evidence. The TabICL classifier source and pinned checkpoint
retain their upstream BSD-3-Clause terms. See the
[third-party notices](licenses/third-party.md) for the scope of these terms,
dataset attribution, checkpoint provenance, and dependency licenses.

Qu, J., Holzmüller, D., Varoquaux, G., and Le Morvan, M. (2026).
[*TabICLv2: A better, faster, scalable, and open tabular foundation model*](https://arxiv.org/abs/2602.11139).
