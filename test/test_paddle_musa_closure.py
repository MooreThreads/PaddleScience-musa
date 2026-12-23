from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest import mock


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import paddle_musa_closure as closure


ARTIFACT = Path("/artifacts/paddle-musa-607ef3c0.tar")


class ClosureHostileFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Hostile evidence is intentionally retained; this task performs no cleanup.
        cls.base = Path(tempfile.mkdtemp(prefix="paddle-musa-closure-", dir="/outputs"))

    def assert_rejected(self, callable_):
        with self.assertRaises((closure.ClosureError, OSError, tarfile.TarError)):
            callable_()

    def test_exact_artifact_and_source(self):
        rows, commit = closure.archive_entries(ARTIFACT)
        closure.verify_manifest(rows, closure.DEFAULT_MANIFEST)
        self.assertEqual(commit, closure.COMMIT)
        root = closure.extract(ARTIFACT, self.base / "retained")
        closure.verify_source(root, closure.DEFAULT_MANIFEST)

    def test_truncated_artifact(self):
        target = self.base / "truncated.tar"
        with ARTIFACT.open("rb") as source, target.open("xb") as output:
            output.write(source.read(closure.ARTIFACT_SIZE - 512))
        self.assert_rejected(lambda: closure.archive_entries(target))

    def test_extra_path(self):
        root = closure.extract(ARTIFACT, self.base / "extra")
        (root / "UNTRACKED").write_bytes(b"hostile\n")
        self.assert_rejected(lambda: closure.verify_source(root, closure.DEFAULT_MANIFEST))

    def test_altered_mode(self):
        root = closure.extract(ARTIFACT, self.base / "mode")
        target = root / "README.md"
        target.chmod(target.stat().st_mode | 0o111)
        self.assert_rejected(lambda: closure.verify_source(root, closure.DEFAULT_MANIFEST))

    def test_symlink_escape(self):
        root = closure.extract(ARTIFACT, self.base / "escape")
        target = root / "escape-link"
        target.symlink_to("../outside")
        self.assert_rejected(lambda: closure.verify_source(root, closure.DEFAULT_MANIFEST))

    def test_nested_git(self):
        root = closure.extract(ARTIFACT, self.base / "git")
        (root / "nested" / ".git").mkdir(parents=True)
        self.assert_rejected(lambda: closure.verify_source(root, closure.DEFAULT_MANIFEST))

    def test_wrong_commit(self):
        target = self.base / "wrong-commit.tar"
        data = ARTIFACT.read_bytes()
        self.assertIn(closure.COMMIT.encode(), data)
        data = data.replace(closure.COMMIT.encode(), b"0" * 40)
        target.write_bytes(data)
        hostile_sha = closure.digest(target)
        with mock.patch.object(closure, "ARTIFACT_SHA256", hostile_sha):
            with self.assertRaisesRegex(closure.ClosureError, "commit mismatch"):
                closure.archive_entries(target)


if __name__ == "__main__":
    unittest.main()
