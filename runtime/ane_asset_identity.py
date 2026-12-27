#!/usr/bin/env python3
"""Local asset and runtime fingerprints for VAD resume checks.

Fingerprints are SHA256 hashes of metadata and small configuration files.
Large weight files are identified by path, size, and mtime to avoid rereading
several GB on every planning pass. No fingerprint contains secrets.
"""
from __future__ import annotations

import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

IDENTITY_VERSION = 1
SMALL_FILE_HASH_MAX = 16 * 1024 * 1024
# Canonical relative paths from the project root (sources were moved to
# runtime/ and export/; `export` is imported via importlib).
PIPELINE_SOURCE_FILES = (
    "runtime/ane_asset_identity.py",
    "runtime/ane_defaults.py",
    "runtime/ane_pipeline.py",
    "runtime/ane_worker.py",
    "runtime/degeneracy.py",
    "export/export_voxtral_decoder.py",
    "export/export_voxtral_encoder.py",
)
PACKAGE_NAMES = (
    "coreai-core",
    "coreai-opt",
    "coreai-torch",
    "huggingface-hub",
    "mistral-common",
    "numpy",
    "torch",
    "transformers",
)


def _hash_payload(payload) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_identity(path: Path) -> dict:
    path = path.expanduser().resolve()
    try:
        stat = path.stat()
    except OSError:
        return {"path": str(path), "exists": False, "kind": "file"}
    result = {
        "path": str(path),
        "exists": True,
        "kind": "file",
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if stat.st_size <= SMALL_FILE_HASH_MAX:
        try:
            result["sha256"] = _sha256_file(path)
        except OSError as error:
            # Possible TOCTOU between stat and read: record the failure in the
            # fingerprint instead of letting a raw exception propagate.
            result["read_error"] = type(error).__name__
    return result


def _directory_identity(path: Path) -> dict:
    path = path.expanduser().resolve()
    try:
        stat = path.stat()
    except OSError:
        return {"path": str(path), "exists": False, "kind": "directory"}
    files = []
    try:
        candidates = sorted(path.rglob("*"), key=lambda item: str(item.relative_to(path)))
    except OSError as error:
        return {
            "path": str(path), "exists": True, "kind": "directory",
            "mtime_ns": int(stat.st_mtime_ns), "scan_error": type(error).__name__,
            "files": [],
        }
    for file in candidates:
        relative = str(file.relative_to(path))
        try:
            if not file.is_file():
                continue
            file_stat = file.stat()
        except OSError as error:
            files.append({"path": relative, "exists": False, "read_error": type(error).__name__})
            continue
        entry = {
            "path": relative,
            "size": int(file_stat.st_size),
            "mtime_ns": int(file_stat.st_mtime_ns),
        }
        # Tokenizer, processor configs, and other small files are hashed so
        # any rewrite inside the directory does not go unnoticed.
        if file_stat.st_size <= SMALL_FILE_HASH_MAX:
            try:
                entry["sha256"] = _sha256_file(file)
            except OSError as error:
                entry["read_error"] = type(error).__name__
        files.append(entry)
    return {
        "path": str(path),
        "exists": True,
        "kind": "directory",
        "mtime_ns": int(stat.st_mtime_ns),
        "files": files,
    }


def path_identity(value) -> dict:
    path = Path(value).expanduser().resolve()
    return _directory_identity(path) if path.is_dir() else _file_identity(path)


def assets_identity(model_dir, encoder, chunks, lm_head) -> dict:
    return {
        "version": IDENTITY_VERSION,
        "model_dir": path_identity(model_dir),
        "encoder": path_identity(encoder),
        "chunks": [path_identity(path) for path in chunks],
        "lm_head": path_identity(lm_head),
    }


def assets_fingerprint(model_dir, encoder, chunks, lm_head) -> str:
    return _hash_payload(assets_identity(model_dir, encoder, chunks, lm_head))


def runtime_fingerprint() -> str:
    """Hash of source files and package versions that can affect generated IDs."""
    # This file lives in runtime/: the project root is parents[1].
    root = Path(__file__).resolve().parents[1]
    sources = {
        relative_path: _sha256_file(root / relative_path)
        for relative_path in PIPELINE_SOURCE_FILES
    }
    packages = {}
    for package in PACKAGE_NAMES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return _hash_payload({
        "version": IDENTITY_VERSION,
        "sources": sources,
        "packages": packages,
    })
