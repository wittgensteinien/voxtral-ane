"""Chemins portables du projet, sans dépendances tierces.

Les défauts conservent les emplacements historiques : temporaires pour les
artefacts, persistants pour les corpus. Chaque racine peut être déplacée par une
variable d'environnement. Les chemins relatifs fournis dans les variables sont
résolus depuis la racine du projet, jamais depuis le répertoire courant.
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
    """Racine des artefacts temporaires (``VOXTRAL_WORK_DIR``)."""
    return _env_path("VOXTRAL_WORK_DIR", Path(tempfile.gettempdir()))


def validation_dir() -> Path:
    """Corpus et résultats de validation (``VOXTRAL_VALIDATION_DIR``)."""
    return _env_path("VOXTRAL_VALIDATION_DIR", work_dir() / "voxtral-validation")


def generalization_dir() -> Path:
    """Corpus FLEURS de 40 clips (``VOXTRAL_GENERALIZATION_DIR``)."""
    return _env_path(
        "VOXTRAL_GENERALIZATION_DIR",
        Path.home() / ".local" / "share" / "voxtral-generalization-40",
    )


def attribution_dir() -> Path:
    """Corpus d'attribution encodeur/décodeur (``VOXTRAL_ATTRIBUTION_DIR``)."""
    return _env_path(
        "VOXTRAL_ATTRIBUTION_DIR",
        Path.home() / ".local" / "share" / "voxtral-generalization",
    )


def exports_dir() -> Path:
    """Exports ANE temporaires (``VOXTRAL_EXPORTS_DIR``)."""
    return _env_path("VOXTRAL_EXPORTS_DIR", work_dir() / "voxtral-exports")


def worker_socket() -> Path:
    """Socket Unix du worker local (``VOXTRAL_WORKER_SOCKET``)."""
    return _env_path("VOXTRAL_WORKER_SOCKET", work_dir() / "voxtral-ane-worker.sock")
