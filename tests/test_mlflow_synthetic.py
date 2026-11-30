"""Exercise native associations in a temporary, model-free SQLite store."""

from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tracking import configure_local_tracing, inspect_stored, span, verify_prompt_associations


@unittest.skipUnless(find_spec("mlflow"), "optional MLflow integration dependency")
class NativeAssociationTest(unittest.TestCase):
    def test_readback_requires_native_trace_and_run_links(self):
        path = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"MLFLOW_DISABLE_TELEMETRY": "true"}))
        import mlflow

        self.addCleanup(mlflow.set_tracking_uri, mlflow.get_tracking_uri())
        self.addCleanup(mlflow.set_registry_uri, mlflow.get_registry_uri())
        self.addCleanup(mlflow.tracing.reset)
        uri = f"sqlite:///{path / 'synthetic.db'}"
        mlflow.set_tracking_uri(uri)
        mlflow.set_registry_uri(uri)
        client = mlflow.MlflowClient()
        experiment = client.create_experiment("Synthetic associations", artifact_location=(path / "artifacts").as_uri())
        configure_local_tracing(mlflow, experiment)
        prompt = mlflow.genai.register_prompt(name="synthetic_context", template="synthetic only")
        inputs = {"synthetic": True}
        outputs = {"value": 0.5}
        with mlflow.start_run(experiment_id=experiment) as run:
            run_id = run.info.run_id
            with span(mlflow, "synthetic_test", run_id=run_id) as trace:
                trace.set_inputs(inputs)
                trace.set_outputs(outputs)
            mlflow.flush_trace_async_logging()
            trace_id = trace.trace_id
            with self.assertRaisesRegex(ValueError, "Native trace prompt association missing"):
                verify_prompt_associations(client, experiment, run_id, trace_id, prompt.uri)
            client.link_prompt_versions_to_trace([prompt], trace_id)
            with self.assertRaisesRegex(ValueError, "Native run prompt association missing"):
                verify_prompt_associations(client, experiment, run_id, trace_id, prompt.uri)
            client.link_prompt_version_to_run(run_id, prompt.uri)

        reader = mlflow.MlflowClient()
        verify_prompt_associations(reader, experiment, run_id, trace_id, prompt.uri)
        inspect_stored(mlflow, run_id, trace_id, inputs, outputs, [], root_name="synthetic_test", prompt_uri=prompt.uri)
