"""Portable project paths with no third-party dependencies.

Defaults preserve historical locations: temporary directories for artifacts,
persistent directories for corpora. Each root can be relocated via an
environment variable. Relative paths provided in environment variables are
resolved from the project root, never from the current working directory.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "Voxtral-Mini-4B-Realtime-2602"
DEFAULT_ANE_ASSETS_DIR = PROJECT_ROOT / "assets" / "ane"


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    if not raw:
        return default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def work_dir() -> Path:
    """Root directory for temporary artifacts (``VOXTRAL_WORK_DIR``)."""
    return _env_path("VOXTRAL_WORK_DIR", Path(tempfile.gettempdir()))


def validation_dir() -> Path:
    """Validation corpus and results (``VOXTRAL_VALIDATION_DIR``)."""
    return _env_path("VOXTRAL_VALIDATION_DIR", work_dir() / "voxtral-validation")


def generalization_dir() -> Path:
    """40-clip FLEURS corpus (``VOXTRAL_GENERALIZATION_DIR``)."""
    return _env_path(
        "VOXTRAL_GENERALIZATION_DIR",
        Path.home() / ".local" / "share" / "voxtral-generalization-40",
    )


def attribution_dir() -> Path:
    """Encoder/decoder attribution corpus (``VOXTRAL_ATTRIBUTION_DIR``)."""
    return _env_path(
        "VOXTRAL_ATTRIBUTION_DIR",
        Path.home() / ".local" / "share" / "voxtral-generalization",
    )


def exports_dir() -> Path:
    """Temporary ANE exports (``VOXTRAL_EXPORTS_DIR``)."""
    return _env_path("VOXTRAL_EXPORTS_DIR", work_dir() / "voxtral-exports")


def worker_socket() -> Path:
    """Unix socket for the local worker (``VOXTRAL_WORKER_SOCKET``)."""
    return _env_path("VOXTRAL_WORKER_SOCKET", work_dir() / "voxtral-ane-worker.sock")
