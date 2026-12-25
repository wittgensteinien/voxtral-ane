#!/usr/bin/env python3
"""Tests purs des chemins canoniques et des empreintes (stdlib uniquement).

Aucun asset ANE, aucun corpus : seuls les fichiers sources du projet et le
module tools.paths sont lus.
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime.ane_asset_identity import (  # noqa: E402
    PACKAGE_NAMES,
    PIPELINE_SOURCE_FILES,
    runtime_fingerprint,
)
from tools.paths import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    PROJECT_ROOT,
    validation_dir,
    worker_socket,
)

ROOT = Path(__file__).resolve().parents[1]


class ProjectRootTest(unittest.TestCase):
    def test_test_root_is_project_root(self):
        self.assertEqual(ROOT, PROJECT_ROOT)

    def test_identity_module_root_is_parents_of_runtime(self):
        import runtime.ane_asset_identity as identity

        module_root = Path(identity.__file__).resolve().parents[1]
        self.assertEqual(module_root, ROOT)
        self.assertEqual(Path(identity.__file__).resolve().parent.name, "runtime")


class PipelineSourcePathsTest(unittest.TestCase):
    def test_sources_are_canonical_relative_paths_that_exist(self):
        for relative in PIPELINE_SOURCE_FILES:
            path = Path(relative)
            self.assertFalse(path.is_absolute(), relative)
            self.assertNotIn("..", path.parts, relative)
            self.assertTrue(
                relative.startswith("runtime/") or relative.startswith("export/"),
                relative,
            )
            self.assertTrue((ROOT / path).is_file(), relative)

    def test_export_sources_point_to_export_package(self):
        self.assertIn("export/export_voxtral_decoder.py", PIPELINE_SOURCE_FILES)
        self.assertIn("export/export_voxtral_encoder.py", PIPELINE_SOURCE_FILES)
        self.assertIn("runtime/ane_pipeline.py", PIPELINE_SOURCE_FILES)


class PackageNamesTest(unittest.TestCase):
    def test_coreai_core_and_huggingface_hub_are_tracked(self):
        self.assertIn("coreai-core", PACKAGE_NAMES)
        self.assertIn("huggingface-hub", PACKAGE_NAMES)


class RuntimeFingerprintTest(unittest.TestCase):
    def test_fingerprint_is_deterministic_sha256_hex(self):
        first = runtime_fingerprint()
        second = runtime_fingerprint()
        self.assertEqual(first, second)
        self.assertRegex(first, re.compile(r"^[0-9a-f]{64}$"))


class ToolsPathsTest(unittest.TestCase):
    def test_default_model_dir_is_under_project_root(self):
        self.assertEqual(
            DEFAULT_MODEL_DIR, PROJECT_ROOT / "models" / "Voxtral-Mini-4B-Realtime-2602"
        )

    def test_working_paths_are_absolute(self):
        self.assertTrue(worker_socket().is_absolute())
        self.assertTrue(validation_dir().is_absolute())

    def test_runtime_socket_defaults_come_from_tools_paths(self):
        for name in ("ane_worker.py", "ane_worker_client.py"):
            source = (ROOT / "runtime" / name).read_text(encoding="utf-8")
            self.assertIn("worker_socket", source, name)
            self.assertNotIn('Path("/tmp', source, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
