"""Stdlib-only packaging tests with disposable synthetic fixtures."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from tools.preflight import scan_files, syntax_checks, verify_hashes


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="sactr-preflight-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "docs").mkdir()
        self.source = self.root / "example.py"
        self.source.write_text("answer = 42\n", encoding="utf-8")
        digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.manifest = self.root / "docs/SOURCE_SHA256.txt"
        self.manifest.write_text(f"{digest}  example.py\n", encoding="utf-8")

    def test_clean_source(self):
        self.assertEqual(verify_hashes(self.root), [])
        self.assertEqual(scan_files(self.root, ["example.py", "docs/SOURCE_SHA256.txt"]), [])

    def test_tampered_hash(self):
        self.source.write_text("answer = 43\n", encoding="utf-8")
        self.assertTrue(any("hash mismatch" in issue for issue in verify_hashes(self.root)))

    def test_prohibited_weight(self):
        (self.root / "weights.pt").write_text("synthetic fixture", encoding="utf-8")
        self.assertTrue(any("prohibited" in issue for issue in scan_files(self.root, ["weights.pt"])))

    def test_secret_is_redacted(self):
        fake = "ghp_" + "A" * 36
        self.source.write_text("# fixture\nvalue = '" + fake + "'\n", encoding="utf-8")
        issues = scan_files(self.root, ["example.py"])
        self.assertTrue(any("example.py:2:" in issue for issue in issues))
        self.assertNotIn(fake, "\n".join(issues))

    def test_manifest_cannot_escape_repository(self):
        self.manifest.write_text("0" * 64 + "  ../outside.py\n", encoding="utf-8")
        self.assertTrue(any("unsafe" in issue for issue in verify_hashes(self.root)))

    def test_oversized_payload(self):
        target = self.root / "oversized.txt"
        with target.open("wb") as handle:
            handle.truncate(5 * 1024 * 1024 + 1)
        self.assertTrue(any("5 MiB" in issue for issue in scan_files(self.root, [target.name])))

    def test_syntax_checks_only_selected_source(self):
        ignored = self.root / ".venv" / "dependency.py"
        ignored.parent.mkdir()
        ignored.write_text("this is not valid Python!", encoding="utf-8")
        self.assertEqual(syntax_checks(self.root, ["example.py"]), [])
        self.assertTrue(syntax_checks(self.root, [".venv/dependency.py"]))


if __name__ == "__main__":
    unittest.main()
