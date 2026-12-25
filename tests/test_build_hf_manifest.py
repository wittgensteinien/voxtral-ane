"""Tests hors ligne du générateur de manifeste Hugging Face."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.hf_assets import ManifestError, verify_snapshot  # noqa: E402

SCRIPT = ROOT / "tools" / "build_hf_manifest.py"


class BuildManifestTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "staging"
        self.root.mkdir()
        self._bundle("decoder.aimodel")

    def _bundle(self, name: str) -> None:
        bundle = self.root / name
        bundle.mkdir()
        (bundle / "metadata.json").write_text('{"assetVersion":"2.0"}')
        (bundle / "main.mlirb").write_bytes(b"fake-mlirb")
        (bundle / "main.hash").write_bytes(b"\x00\x01\xff")

    def _run(self, *arguments: str) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), *arguments],
            cwd=self.temporary.name,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def _valid_arguments(self) -> tuple[str, ...]:
        return (
            "--root", str(self.root),
            "--output", str(self.root / "manifest.json"),
            "--source-repo", "mistralai/Voxtral-Mini-4B-Realtime-2602",
            "--source-revision", "test-revision",
            "--tag", "v0.1.0rc1",
            "--runtime", "coreai-core==1.0.0b3",
        )

    def test_cli_builds_a_manifest_that_verifies_independently(self) -> None:
        (self.root / "tekken.json").write_text('{"tokens":[]}')
        result = self._run(
            *self._valid_arguments(), "decoder.aimodel", "tekken.json"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SHA256 manifest.json:", result.stdout)
        manifest = json.loads((self.root / "manifest.json").read_text())
        verified = verify_snapshot(self.root, manifest)
        self.assertEqual(len(verified.files), 4)
        self.assertEqual(manifest["source_model"]["revision"], "test-revision")
        self.assertEqual(manifest["runtime"]["coreai-core"], "1.0.0b3")
        self.assertEqual(manifest["tag"], "v0.1.0rc1")

    def _benchmark_summary(self) -> Path:
        path = Path(self.temporary.name) / "benchmark-summary.json"
        path.write_text(json.dumps({
            "schema": "bench-gpu-vs-ane/4",
            "source_tree_sha256": "ab" * 32,
            "release_metrics_complete": False,
            "powermetrics": {"requested": True, "parsed": False},
        }))
        return path

    def test_cli_copies_benchmark_metadata_from_summary(self) -> None:
        (self.root / "tekken.json").write_text('{"tokens":[]}')
        summary = self._benchmark_summary()
        result = self._run(
            *self._valid_arguments(),
            "--benchmark-summary", str(summary),
            "decoder.aimodel", "tekken.json",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads((self.root / "manifest.json").read_text())
        benchmark = manifest["benchmark"]
        self.assertEqual(benchmark["schema"], "bench-gpu-vs-ane/4")
        self.assertEqual(benchmark["source_tree_sha256"], "ab" * 32)
        self.assertEqual(
            benchmark["summary_sha256"],
            hashlib.sha256(summary.read_bytes()).hexdigest(),
        )
        self.assertFalse(benchmark["release_metrics_complete"])
        self.assertFalse(benchmark["powermetrics_validated"])
        verify_snapshot(self.root, manifest)

    def test_manifest_rejects_incomplete_benchmark_metadata(self) -> None:
        (self.root / "tekken.json").write_text('{"tokens":[]}')
        summary = self._benchmark_summary()
        result = self._run(
            *self._valid_arguments(),
            "--benchmark-summary", str(summary),
            "decoder.aimodel", "tekken.json",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest_path = self.root / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        del manifest["benchmark"]["powermetrics_validated"]
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaises(ManifestError):
            verify_snapshot(self.root, manifest)

    def test_cli_rejects_an_undeclared_aimodel_bundle(self) -> None:
        self._bundle("extra.aimodel")
        result = self._run(*self._valid_arguments(), "decoder.aimodel")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("undeclared file(s) in .aimodel bundle(s)", result.stderr)
        self.assertIn("extra.aimodel/main.mlirb", result.stderr)
        self.assertFalse((self.root / "manifest.json").exists())

    def test_cli_requires_runtime_versions(self) -> None:
        arguments = tuple(
            value
            for value in self._valid_arguments()
            if value not in {"--runtime", "coreai-core==1.0.0b3"}
        )
        result = self._run(*arguments, "decoder.aimodel")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("au moins un --runtime", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
