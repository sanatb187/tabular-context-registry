from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from adult_scoring import scores, verify_recorded_scores
from runtime import ROOT, read
from smoke import validate_output
from verify_evidence import EVIDENCE, verify_structure, verify_trace


class PortableEvidenceTest(unittest.TestCase):
    def test_exported_chunks_and_trace_lineage(self):
        rows, _ = verify_structure()
        self.assertEqual({arm: len(values) for arm, values in rows.items()}, dict(A=512, B=512, C=512))
        execution = read(EVIDENCE / "execution.json")
        index = read(EVIDENCE / "mlflow.json")
        item = execution["contexts"]["A"]
        trace = deepcopy(index["traces"]["A"])
        trace["associations"][0]["destination_id"] = "unrelated/1"
        with self.assertRaisesRegex(ValueError, "prompt link"):
            verify_trace(trace, "A", item, item["context"], execution)

    def test_rejects_wrong_source_label_and_metrics(self):
        rows = [dict(id=0, label=0, probability=0.2), dict(id=1, label=1, probability=0.8)]
        lines = ["x,<=50K", "x,>50K"]
        recorded = dict(scores([0, 1], [0.2, 0.8]), context_prevalence=0.5)
        verify_recorded_scores(rows, lines, recorded, 0.5)
        with self.assertRaisesRegex(ValueError, "metrics differ"):
            verify_recorded_scores(rows, lines, dict(recorded, roc_auc=0), 0.5)
        rows[0]["label"] = 1
        with self.assertRaisesRegex(ValueError, "labels differ"):
            verify_recorded_scores(rows, lines, recorded, 0.5)

    def test_output_isolation_including_symlinks(self):
        for path in (ROOT / "inputs/new", ROOT / "evidence/new"):
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                validate_output(path)
        with TemporaryDirectory() as folder:
            link = Path(folder) / "alias"
            link.symlink_to(EVIDENCE, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                validate_output(link / "new")
            with self.assertRaisesRegex(ValueError, "must be a new directory"):
                validate_output(Path(folder))
