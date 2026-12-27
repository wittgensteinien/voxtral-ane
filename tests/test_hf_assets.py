"""Stdlib tests for the HF asset loader, without network or Core AI runtime."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime.hf_assets import (  # noqa: E402
    AssetVerificationError,
    ManifestError,
    download_and_verify,
    load_aimodel,
    make_file_entry,
    sha256_file,
    verify_snapshot,
)

BUNDLE = "decoder.aimodel"
FILE_CONTENTS = {
    f"{BUNDLE}/metadata.json": b'{"bundle": "test"}',
    f"{BUNDLE}/main.mlirb": b"mlirb\x00\x01\x02" * 37,
    # Intentionally binary: this is not a hexadecimal digest.
    f"{BUNDLE}/main.hash": bytes([0, 1, 2, 3, 254, 255]) + b"\x00\x80",
    f"{BUNDLE}/weights.bin": b"all bundle files must be declared",
    f"{BUNDLE}/nested/vocab.json": b'{"tokens": ["a", "b"]}',
    "tokenizer.json": b'{"tokenizer": "test"}',
}


def write_files(root: Path, contents: dict[str, bytes]) -> None:
    for relative, payload in contents.items():
        path = root.joinpath(*relative.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


def make_manifest(root: Path) -> dict:
    return {
        "format_version": 1,
        "files": [make_file_entry(root, relative) for relative in FILE_CONTENTS],
    }


def manifest_bytes(manifest: dict) -> bytes:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")


def write_manifest(root: Path, manifest: dict) -> bytes:
    payload = manifest_bytes(manifest)
    (root / "manifest.json").write_bytes(payload)
    return payload


class SnapshotTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "snapshot"
        self.root.mkdir()
        write_files(self.root, FILE_CONTENTS)
        self.manifest = make_manifest(self.root)
        write_manifest(self.root, self.manifest)

    def test_complete_snapshot_and_binary_main_hash_verify(self) -> None:
        # Hugging Face bookkeeping may mirror bundle names; it is not payload.
        hf_metadata = self.root / ".cache/huggingface/download/decoder.aimodel/main.mlirb.metadata"
        hf_metadata.parent.mkdir(parents=True)
        hf_metadata.write_bytes(b"hub bookkeeping")

        verified = verify_snapshot(self.root, self.manifest)

        self.assertEqual(verified.root, self.root)
        self.assertEqual(verified.manifest, self.manifest)
        self.assertEqual(len(verified.files), len(FILE_CONTENTS))
        paths = {entry["path"] for entry in verified.files}
        self.assertNotIn("manifest.json", paths)
        self.assertIn(f"{BUNDLE}/weights.bin", paths)
        self.assertIn(f"{BUNDLE}/nested/vocab.json", paths)
        main_hash = self.root / BUNDLE / "main.hash"
        self.assertEqual(
            sha256_file(main_hash), hashlib.sha256(main_hash.read_bytes()).hexdigest()
        )

    def test_sha256_corruption_is_rejected(self) -> None:
        path = self.root / BUNDLE / "main.mlirb"
        path.write_bytes(b"X" * path.stat().st_size)

        with self.assertRaises(AssetVerificationError):
            verify_snapshot(self.root, self.manifest)

    def test_missing_declared_file_is_rejected(self) -> None:
        (self.root / "tokenizer.json").unlink()

        with self.assertRaises(AssetVerificationError):
            verify_snapshot(self.root, self.manifest)

    def test_extra_file_inside_bundle_is_rejected(self) -> None:
        (self.root / BUNDLE / "unlisted.bin").write_bytes(b"not in manifest")

        with self.assertRaises(AssetVerificationError):
            verify_snapshot(self.root, self.manifest)

    def test_main_hash_missing_is_rejected(self) -> None:
        (self.root / BUNDLE / "main.hash").unlink()

        with self.assertRaises(AssetVerificationError):
            verify_snapshot(self.root, self.manifest)

    def test_required_main_hash_must_be_declared(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["files"] = [
            entry
            for entry in manifest["files"]
            if entry["path"] != f"{BUNDLE}/main.hash"
        ]

        with self.assertRaises(ManifestError):
            verify_snapshot(self.root, manifest)

    def test_path_traversal_absolute_backslash_and_duplicates_are_rejected(
        self,
    ) -> None:
        mutations = []
        traversal = copy.deepcopy(self.manifest)
        traversal["files"][-1]["path"] = "../tokenizer.json"
        mutations.append(("traversal", traversal))
        absolute = copy.deepcopy(self.manifest)
        absolute["files"][-1]["path"] = "/tokenizer.json"
        mutations.append(("absolute", absolute))
        backslash = copy.deepcopy(self.manifest)
        backslash["files"][-1]["path"] = "tokenizer\\json"
        mutations.append(("backslash", backslash))
        duplicate = copy.deepcopy(self.manifest)
        duplicate["files"].append(copy.deepcopy(duplicate["files"][0]))
        mutations.append(("duplicate", duplicate))

        for name, manifest in mutations:
            with self.subTest(name=name):
                with self.assertRaises(ManifestError):
                    verify_snapshot(self.root, manifest)

    def test_invalid_schema_is_rejected(self) -> None:
        invalid_manifests = []
        wrong_version = copy.deepcopy(self.manifest)
        wrong_version["format_version"] = 2
        invalid_manifests.append(wrong_version)
        wrong_digest = copy.deepcopy(self.manifest)
        wrong_digest["files"][0]["sha256"] = "not-a-sha256"
        invalid_manifests.append(wrong_digest)
        wrong_size = copy.deepcopy(self.manifest)
        wrong_size["files"][0]["size"] = -1
        invalid_manifests.append(wrong_size)
        unknown_key = copy.deepcopy(self.manifest)
        unknown_key["unexpected"] = True
        invalid_manifests.append(unknown_key)

        for manifest in invalid_manifests:
            with self.subTest(manifest=manifest):
                with self.assertRaises(ManifestError):
                    verify_snapshot(self.root, manifest)

    def test_symlink_to_blob_outside_snapshot_is_accepted(self) -> None:
        relative = f"{BUNDLE}/main.mlirb"
        external_blob = Path(self.temporary.name) / "external-blob"
        external_blob.write_bytes(FILE_CONTENTS[relative])
        path = self.root.joinpath(*relative.split("/"))
        path.unlink()
        try:
            path.symlink_to(external_blob)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"symlinks unavailable: {error}")

        verified = verify_snapshot(self.root, self.manifest)

        self.assertEqual(verified.root, self.root)
        self.assertTrue(path.is_symlink())

    def test_load_aimodel_uses_async_loader_and_verified_path(self) -> None:
        verified = verify_snapshot(self.root, self.manifest)
        calls = []

        async def fake_loader(path, **kwargs):
            calls.append((path, kwargs))
            return {"loaded": path, "kwargs": kwargs}

        result = asyncio.run(
            load_aimodel(
                verified,
                BUNDLE,
                loader=fake_loader,
                specialization_options="test-options",
            )
        )

        expected_path = str(self.root / BUNDLE)
        self.assertEqual(
            calls, [(expected_path, {"specialization_options": "test-options"})]
        )
        self.assertEqual(result["loaded"], expected_path)

    def test_load_aimodel_rejects_invalid_paths_before_loader(self) -> None:
        verified = verify_snapshot(self.root, self.manifest)
        calls = []

        def fake_loader(path, **kwargs):
            calls.append(path)
            return path

        for relative in ("../decoder.aimodel", "other.aimodel", f"{BUNDLE}/main.mlirb"):
            with self.subTest(relative=relative):
                with self.assertRaises(AssetVerificationError):
                    asyncio.run(load_aimodel(verified, relative, loader=fake_loader))
        self.assertEqual(calls, [])


class DownloadTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        base = Path(self.temporary.name)
        self.source = base / "source"
        self.source.mkdir()
        write_files(self.source, FILE_CONTENTS)
        self.manifest = make_manifest(self.source)
        self.payload = write_manifest(self.source, self.manifest)
        # This file must never be copied by the fake HF client.
        (self.source / "not-requested.txt").write_bytes(b"not requested")
        self.downloads = base / "downloads"
        self.calls = []

        def fake_snapshot_download(repo_id, **kwargs):
            self.calls.append((repo_id, kwargs))
            phase = len(self.calls)
            destination = self.downloads / str(phase)
            destination.mkdir(parents=True)
            for pattern in kwargs["allow_patterns"]:
                source_path = self.source.joinpath(*pattern.split("/"))
                if not source_path.is_file():
                    continue
                destination_path = destination.joinpath(*pattern.split("/"))
                destination_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_path, destination_path)
            return str(destination)

        self.fake_snapshot_download = fake_snapshot_download
        self.hub_module = ModuleType("huggingface_hub")
        self.hub_module.snapshot_download = fake_snapshot_download

    def download(self, **kwargs):
        with patch.dict(sys.modules, {"huggingface_hub": self.hub_module}):
            return download_and_verify("test/repo", **kwargs)

    def test_two_phase_download_copies_only_patterns_and_accepts_good_pin(self) -> None:
        pin = hashlib.sha256(self.payload).hexdigest()
        # Opaque sentinel: test forwarding without embedding a credential-like string.
        token = object()
        verified = self.download(
            revision="test-revision",
            cache_dir=Path(self.temporary.name) / "cache",
            local_dir=Path(self.temporary.name) / "local",
            token=token,
            manifest_sha256=pin,
        )

        self.assertEqual(len(self.calls), 2)
        first_kwargs = self.calls[0][1]
        second_kwargs = self.calls[1][1]
        self.assertEqual(first_kwargs["allow_patterns"], ["manifest.json"])
        self.assertEqual(
            second_kwargs["allow_patterns"],
            ["manifest.json"] + [entry["path"] for entry in self.manifest["files"]],
        )
        self.assertEqual(first_kwargs["revision"], "test-revision")
        self.assertIs(second_kwargs["token"], token)
        self.assertEqual(verified.root, self.downloads / "2")
        self.assertFalse((verified.root / "not-requested.txt").exists())
        self.assertEqual(len(verified.files), len(FILE_CONTENTS))

    def test_bad_manifest_pin_is_rejected_before_large_download(self) -> None:
        with self.assertRaises(ManifestError):
            self.download(manifest_sha256="0" * 64)

        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0][1]["allow_patterns"], ["manifest.json"])

    def test_manifest_change_between_phases_is_rejected(self) -> None:
        original_fake = self.fake_snapshot_download

        def changing_download(repo_id, **kwargs):
            result = original_fake(repo_id, **kwargs)
            if len(self.calls) == 2:
                changed = copy.deepcopy(self.manifest)
                changed["tag"] = "changed-between-phases"
                write_manifest(Path(result), changed)
            return result

        self.hub_module.snapshot_download = changing_download
        with self.assertRaises(ManifestError):
            self.download()

    def test_subset_streaming_downloads_and_verifies_streaming_plus_root_only(self) -> None:
        streaming_contents = dict(FILE_CONTENTS)
        streaming_contents.update({
            "streaming/encoder/encoder.aimodel/metadata.json": b'{"s": 1}',
            "streaming/encoder/encoder.aimodel/main.mlirb": b"enc-stream",
            "streaming/encoder/encoder.aimodel/main.hash": b"\x01\x02",
            "streaming/embed_tokens.fp16.npy": b"embed-table",
        })
        write_files(self.source, streaming_contents)
        self.manifest = {
            "format_version": 1,
            "files": [make_file_entry(self.source, rel) for rel in streaming_contents],
        }
        self.payload = write_manifest(self.source, self.manifest)
        pin = hashlib.sha256(self.payload).hexdigest()

        verified = self.download(manifest_sha256=pin, subset="streaming")
        verified_paths = {entry["path"] for entry in verified.files}
        self.assertIn("tokenizer.json", verified_paths)
        self.assertIn("streaming/embed_tokens.fp16.npy", verified_paths)
        self.assertIn("streaming/encoder/encoder.aimodel/main.mlirb", verified_paths)
        self.assertNotIn(f"{BUNDLE}/main.mlirb", verified_paths)
        self.assertFalse((verified.root / BUNDLE).exists())

        loaded = asyncio.run(
            load_aimodel(
                verified,
                "streaming/encoder/encoder.aimodel",
                loader=lambda p: p,
            )
        )
        self.assertEqual(loaded, str(verified.root / "streaming/encoder/encoder.aimodel"))
        with self.assertRaises(AssetVerificationError):
            asyncio.run(load_aimodel(verified, BUNDLE, loader=lambda p: p))

        offline = self.download(manifest_sha256=pin, subset="offline")
        offline_paths = {entry["path"] for entry in offline.files}
        self.assertIn(f"{BUNDLE}/main.mlirb", offline_paths)
        self.assertIn("tokenizer.json", offline_paths)
        self.assertNotIn("streaming/embed_tokens.fp16.npy", offline_paths)

        with self.assertRaises(ValueError):
            self.download(manifest_sha256=pin, subset="unknown")


if __name__ == "__main__":
    unittest.main(verbosity=2)
