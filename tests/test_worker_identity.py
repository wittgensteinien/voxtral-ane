#!/usr/bin/env python3
"""Tests for load-time identity fingerprints, with a fake pipeline and no ANE."""
from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime.ane_worker as worker_module  # noqa: E402
from runtime.ane_asset_identity import assets_fingerprint, runtime_fingerprint  # noqa: E402
from eval.vad_chunk_validate import DirectTranscriber  # noqa: E402


class FakePipeline:
    modify_path = None

    def __init__(self, config):
        self.cfg = config
        self.loaded = False
        self.load_seconds = 0.0
        self.request_count = 0

    async def load(self, load_encoder=True):
        if self.modify_path is not None:
            self.modify_path.write_bytes(b"modified-during-load")
        self.loaded = True


def make_assets(root: Path):
    model = root / "model"
    model.mkdir()
    (model / "tekken.json").write_text("{}", encoding="utf-8")
    encoder = root / "encoder.aimodel"
    chunk = root / "chunk.aimodel"
    lm_head = root / "lm.aimodel"
    for path in (encoder, chunk, lm_head):
        path.write_bytes(b"asset")
    return model, encoder, chunk, lm_head


def make_args(root: Path, model, encoder, chunk, lm_head):
    return SimpleNamespace(
        model_dir=model,
        encoder=encoder,
        chunks=[chunk],
        lm_head=lm_head,
        t_mel=1600,
        ctx=512,
        prefill_qlen=8,
        compute_unit="neural-engine",
        lm_device="ane",
        max_new=1024,
        spec_draft=32,
        fallback="auto",
        socket=root / "worker.sock",
    )


class WorkerIdentityTest(unittest.TestCase):
    def test_json_safe_preserves_transcribed_text(self):
        home = str(Path.home())
        text = f"literal dictation {home}/path"
        self.assertEqual(worker_module.json_safe({"text": text})["text"], text)

    def test_worker_reports_load_time_identity_after_asset_replacement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, encoder, chunk, lm_head = make_assets(root)
            args = make_args(root, model, encoder, chunk, lm_head)
            with patch.object(worker_module, "AnePipeline", FakePipeline):
                state = worker_module.WorkerState(args)
                asyncio.run(state.load())
            expected = assets_fingerprint(model, encoder, [chunk], lm_head)
            self.assertEqual(state.loaded_assets_sha256, expected)
            self.assertEqual(state.loaded_runtime_sha256, runtime_fingerprint())
            encoder.write_bytes(b"replacement-after-load")
            self.assertEqual(state.loaded_assets_sha256, expected)
            self.assertNotEqual(assets_fingerprint(model, encoder, [chunk], lm_head), expected)
            health = worker_module.json_safe(state.health())
            self.assertEqual(health["config"]["assets_sha256"], expected)

    def test_worker_rejects_modification_during_load(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, encoder, chunk, lm_head = make_assets(root)
            args = make_args(root, model, encoder, chunk, lm_head)

            class ModifyingPipeline(FakePipeline):
                pass

            ModifyingPipeline.modify_path = encoder
            with patch.object(worker_module, "AnePipeline", ModifyingPipeline):
                with self.assertRaises(RuntimeError):
                    asyncio.run(worker_module.WorkerState(args).load())

    def test_direct_rejects_modification_during_load(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, encoder, chunk, lm_head = make_assets(root)
            args = make_args(root, model, encoder, chunk, lm_head)

            class ModifyingPipeline(FakePipeline):
                pass

            ModifyingPipeline.modify_path = encoder
            with patch("runtime.ane_pipeline.AnePipeline", ModifyingPipeline):
                with self.assertRaises(RuntimeError):
                    asyncio.run(DirectTranscriber(args).start())


if __name__ == "__main__":
    unittest.main(verbosity=2)
