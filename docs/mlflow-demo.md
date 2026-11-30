# Inspect the TabICLv2 traces in MLflow

The captures below come from the original local MLflow cohort store. The
[portable export](evidence.md) can verify their lineage offline. To browse a fresh
three-trace run in a public checkout, follow the
[smoke demo instructions](../README.md#run-the-three-prediction-smoke-demo-and-open-mlflow).

## Follow Context B

In **GenAI → Traces**, open the Context B trace
`tr-210c09b0a616a4ada1e0b99c02c18799`. Its four stages resolve and verify the
context, reconstruct the ordered rows, fit and prepare the KV cache, and
execute inference. The root records row 190, the checkpoint and execution
fingerprints, and the probability `0.7888672947883606`.

[![Context B inference trace with execution stages and a native linked prompt.](figures/mlflow-context-b-inference-trace.png)](figures/mlflow-context-b-inference-trace.png)

The native linked prompt resolves to `prompts:/adult_income_independent250/1`.
In **Prompts**, open that context and select version 1. Its JSON template
records the selection policy, typed feature schema, ordered row ID
fingerprint, and context fingerprint. The independent
[Context B pin](../inputs/pins/adult_income_independent250.json) identifies the
expected manifest and reconstructed content.

[![Registered Context B manifest in MLflow Prompt Registry, version 1.](figures/mlflow-context-b-registered-manifest.png)](figures/mlflow-context-b-registered-manifest.png)

## Compare the historical runs

With access to the original store, use the same read-only MLflow server command
as the smoke demo, replacing `runs/new-smoke/mlflow.db` with
`runs/frozen-cohort/mlflow.db`. Run it from the original workspace so the stored
artifact locations remain valid. The inference run is
`d48acb076e00435997fb37b20417b7b6` in experiment **Adult TabICLv2 frozen cohort**.

In **GenAI → Traces**, select the three trace IDs and choose **Compare**.
Expand the root inputs and outputs to see the shared row and execution
fingerprint, distinct context versions, and probabilities. In **Model training
→ Runs**, compare the scoring runs with **Parameters** and **Metrics** expanded.

| Context | Trace ID | Scoring run ID |
| --- | --- | --- |
| A | `tr-4e9f6173e69e16b6b0a83bee4707dd55` | `5fefd4dc76074e33bfac87d7e5bf5a5b` |
| B | `tr-210c09b0a616a4ada1e0b99c02c18799` | `c8cd47ee061b4fb8ad330b13b96320cb` |
| C | `tr-b7541b4fce649639b5b66c09e624d64b` | `b4efde6a07cf4ad5a400da9bbee13ce8` |

See the [trace comparison](figures/mlflow-three-context-trace-comparison.png)
and the [scoring comparison](figures/mlflow-scoring-run-comparison.png) for
the captured views.
