from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cohort import verify_chunks
from runtime import atomic, digest, fingerprint
from tabicl_adapter import IDENTITY


class CohortTest(unittest.TestCase):
    def test_chunk_order_coverage_and_recorded_checksums(self):
        ids = list(range(512))
        contract = {"pins": {arm: {"uri": f"prompts:/{arm}/1"} for arm in "ABC"}}
        report = {"run_id": "synthetic", "chunk_sha256": {}}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            chunks = root / "chunks"
            chunks.mkdir()
            for arm, pin in contract["pins"].items():
                for offset in range(0, 512, 32):
                    rows = [{"id": row_id, "probability": 0.4}
                            for row_id in ids[offset:offset + 32]]
                    body = dict(arm=arm, run_id=report["run_id"], context=pin,
                                checkpoint_sha256=IDENTITY["sha256"],
                                execution_sha256=fingerprint(contract), records=rows)
                    path = chunks / f"{arm}-{offset:03}.json"
                    atomic(path, {"body": body, "sha256": fingerprint(body)})
                    report["chunk_sha256"][path.name] = digest(path)
            self.assertEqual([row["id"] for row in verify_chunks(root, contract, report, ids)["A"]], ids)
            with self.assertRaisesRegex(ValueError, "rows or probabilities"):
                verify_chunks(root, contract, report, ids[::-1])
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "execution inventory"):
                verify_chunks(root, contract, report, ids)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "coverage"):
                verify_chunks(root, contract, report, ids)
