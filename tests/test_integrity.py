from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from adult_inputs import context_template
from adult_scoring import scores
from context_registry import content_hash, verify_manifest
from runtime import ROOT, atomic, fingerprint, read
from smoke import verify
from tabicl_adapter import IDENTITY, OPTIONS, make_classifier, positive_probability, verify_checkpoint


class IntegrityTest(unittest.TestCase):
    def test_frozen_manifest_pins(self):
        study = read(ROOT / "inputs/study.json")
        for arm in "ABC":
            template, pin = context_template(study, arm)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_manifest(template + " ", pin["uri"], pin)

    def test_context_index_alignment(self):
        x = pd.DataFrame({"value": [1, 2]}, index=[4, 5])
        y = pd.Series([1, 0], index=[5, 4])
        with self.assertRaisesRegex(ValueError, "matching, unique"):
            content_hash(x, y)

    def test_smoke_rejects_self_consistent_contract_with_wrong_frozen_identities(self):
        study = read(ROOT / "inputs/study.json")
        original = {
            "checkpoint": IDENTITY,
            "options": OPTIONS,
            "row_id": study["smoke_row_id"],
            "pins": {arm: context_template(study, arm)[1] for arm in study["contexts"]},
            "schema_sha256": study["schema_sha256"],
            "cohort_sha256": study["evaluation_sha256"],
        }
        for field, message in [
            ("pins", "Context pins"),
            ("schema_sha256", "Feature schema"),
            ("cohort_sha256", "Evaluation cohort"),
            (None, "Missing smoke tracking database"),
        ]:
            with self.subTest(field=field), TemporaryDirectory() as folder:
                contract = deepcopy(original)
                if field == "pins":
                    contract["pins"]["A"]["content_sha256"] = "0" * 64
                elif field is not None:
                    contract[field] = "0" * 64
                output = Path(folder)
                atomic(output / "contract.json", contract)
                atomic(output / "predictions.json", {
                    "row_id": contract["row_id"],
                    "calls": 3,
                    "contexts": {arm: {"context": pin} for arm, pin in contract["pins"].items()},
                    "execution_sha256": fingerprint(contract),
                })
                with self.assertRaisesRegex(ValueError, message):
                    verify(output)

    def test_class_mapping_shape_finiteness_and_normalization(self):
        self.assertEqual(positive_probability([1, 0], [[0.8, 0.2]]), 0.8)
        self.assertEqual(positive_probability([0, 1], [[0.2, 0.8]]), 0.8)
        for classes, values in [([0, 2], [[0.2, 0.8]]), ([0, 1], [[1, 1]]),
                                ([0, 1], [[np.nan, 1]]), ([0, 1], [0.2, 0.8])]:
            with self.subTest(classes=classes, values=values), self.assertRaises(ValueError):
                positive_probability(classes, values)

    @unittest.skipUnless(find_spec("tabicl"), "optional inference package")
    def test_pinned_adapter_options_without_checkpoint_load(self):
        from tabicl import TabICLClassifier

        path = Path("never-loaded.ckpt")
        estimator = make_classifier(TabICLClassifier, path, {})
        self.assertEqual(estimator.model_path, path)
        self.assertEqual(estimator.softmax_temperature, 0.9)
        self.assertEqual({key: estimator.get_params()[key] for key in OPTIONS}, OPTIONS)
        self.assertFalse(hasattr(estimator, "model_"))

    def test_checkpoint_rejects_wrong_bytes(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.ckpt"
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Checkpoint size or SHA-256"):
                verify_checkpoint(path)

    def test_score_ties(self):
        self.assertEqual(scores([0, 1], [0.5, 0.5])["roc_auc"], 0.5)

    def test_atomic_collision(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "artifact.json"
            atomic(path, {"value": 1})
            with self.assertRaises(FileExistsError):
                atomic(path, {"value": 2})
            self.assertEqual(read(path), {"value": 1})
