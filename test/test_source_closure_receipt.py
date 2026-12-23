import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import source_closure_receipt as receipt


class SourceClosureReceiptHostileControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = receipt.validate()
        cls.base = Path(tempfile.mkdtemp(prefix="source-closure-receipt-", dir="/outputs"))

    def rejected(self, data, pattern):
        path = self.base / f"hostile-{len(list(self.base.iterdir()))}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(receipt.ReceiptError, pattern):
            receipt.validate(path)

    def test_exact_inconclusive_receipt(self):
        self.assertFalse(self.data["closure_complete"])
        self.assertEqual(len(self.data["repositories"]), 3)

    def test_repository_omission(self):
        data = copy.deepcopy(self.data)
        data["repositories"].pop()
        self.rejected(data, "exactly three")

    def test_remote_substitution(self):
        data = copy.deepcopy(self.data)
        data["repositories"][1]["source"] = "https://github.com/PaddlePaddle/Paddle.git"
        self.rejected(data, "source mismatch")

    def test_commit_substitution(self):
        data = copy.deepcopy(self.data)
        data["repositories"][2]["commit"] = "0" * 40
        self.rejected(data, "commit mismatch")

    def test_tree_substitution(self):
        data = copy.deepcopy(self.data)
        data["repositories"][0]["tree"] = "0" * 40
        self.rejected(data, "tree mismatch")

    def test_manifest_digest_substitution(self):
        data = copy.deepcopy(self.data)
        data["repositories"][0]["manifest_sha256"] = "0" * 64
        self.rejected(data, "manifest_sha256 mismatch")

    def test_false_go(self):
        data = copy.deepcopy(self.data)
        data["verdict"] = "GO"
        data["closure_complete"] = True
        self.rejected(data, "fail closed")


if __name__ == "__main__":
    unittest.main()
