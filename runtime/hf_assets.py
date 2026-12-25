"""Téléchargement et vérification hors ligne des assets Hugging Face.

Le module ne dépend que de la bibliothèque standard à l'import.
``huggingface_hub`` est importé dans :func:`download_and_verify` et
``coreai.runtime`` seulement dans :func:`load_aimodel` lorsqu'aucun loader de
test n'est fourni.

Les chemins du manifeste sont des chemins relatifs POSIX canoniques.  Les
symlinks présents dans un cache HF sont volontairement suivis pour la lecture :
un blob peut donc avoir une cible résolue hors de la racine du snapshot.  Le
confinement de sécurité est lexical, sur les chemins déclarés, et ne repose pas
sur la résolution des cibles.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import inspect
import json
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

__all__ = [
    "AssetVerificationError",
    "ManifestError",
    "VerifiedSnapshot",
    "download_and_verify",
    "load_aimodel",
    "make_file_entry",
    "sha256_file",
    "verify_snapshot",
]

_MANIFEST_NAME = "manifest.json"
_HF_HUB_METADATA_DIR = ".cache/huggingface"
_FORMAT_VERSION = 1
_REQUIRED_BUNDLE_FILES = ("metadata.json", "main.mlirb", "main.hash")
_MANIFEST_KEYS = frozenset(
    {"format_version", "files", "source_model", "runtime", "tag", "benchmark"}
)
_BENCHMARK_KEYS = frozenset(
    {
        "schema",
        "source_tree_sha256",
        "summary_sha256",
        "release_metrics_complete",
        "powermetrics_validated",
    }
)
_ENTRY_KEYS = frozenset({"path", "sha256", "size"})
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_READ_SIZE = 1024 * 1024


class ManifestError(ValueError):
    """Le manifeste est invalide, non authentifié ou a changé pendant le téléchargement."""


class AssetVerificationError(ValueError):
    """Un fichier déclaré ou le contenu d'un bundle ne correspond pas au manifeste."""


@dataclass(frozen=True)
class VerifiedSnapshot:
    """Racine et entrées dont les empreintes ont été vérifiées.

    ``files`` conserve l'ordre du manifeste et contient une copie des entrées
    ``{path, sha256, size}``.  Le manifeste lui-même est copié afin qu'une
    modification ultérieure du dictionnaire d'entrée ne change pas le snapshot.
    """

    root: Path
    manifest: dict[str, Any]
    files: tuple[dict[str, Any], ...]


def _validate_relative_path(value: Any) -> str:
    """Valide un chemin relatif POSIX sans toucher au système de fichiers."""
    if not isinstance(value, str) or not value:
        raise ManifestError("file path must be a non-empty string")
    if "\x00" in value:
        raise ManifestError("file path contains a NUL byte")
    if "\\" in value:
        raise ManifestError(f"backslash is forbidden in file path: {value!r}")
    # PureWindowsPath détecte aussi C:/..., C:... et les chemins UNC, même
    # lorsque le vérificateur tourne sur POSIX.
    windows_path = PureWindowsPath(value)
    if value.startswith("/") or Path(value).is_absolute() or windows_path.drive:
        raise ManifestError(f"absolute file path is forbidden: {value!r}")
    parts = value.split("/")
    # Les segments vides et '.' sont refusés pour éviter les alias de chemins et
    # les doublons qui seraient difficiles à détecter sur des FS différents.
    if any(part in {"", ".", ".."} for part in parts):
        raise ManifestError(f"non-canonical or traversing file path: {value!r}")
    return value


def _path_from_relative(root: Path, relative_path: str) -> Path:
    """Joint un chemin déjà validé sans résoudre ses symlinks."""
    return root.joinpath(*relative_path.split("/"))


def _bundle_roots_for_file(relative_path: str) -> set[str]:
    """Retourne les racines .aimodel qui contiennent ce fichier."""
    parts = relative_path.split("/")
    return {
        "/".join(parts[: index + 1])
        for index, part in enumerate(parts[:-1])
        if part.endswith(".aimodel")
    }


def _validate_manifest(manifest: Any) -> tuple[list[dict[str, Any]], set[str]]:
    """Valide le schéma et retourne des entrées copiées et les bundles déclarés."""
    if not isinstance(manifest, Mapping):
        raise ManifestError("manifest must be a JSON object")
    unknown_keys = set(manifest) - _MANIFEST_KEYS
    if unknown_keys:
        names = ", ".join(sorted(str(key) for key in unknown_keys))
        raise ManifestError(f"unknown top-level manifest key(s): {names}")
    if "format_version" not in manifest:
        raise ManifestError("manifest.format_version is required")
    version = manifest["format_version"]
    if type(version) is not int or version != _FORMAT_VERSION:
        raise ManifestError("manifest.format_version must be exactly 1")
    if "benchmark" in manifest:
        benchmark = manifest["benchmark"]
        if not isinstance(benchmark, Mapping) or set(benchmark) != _BENCHMARK_KEYS:
            raise ManifestError(
                "manifest.benchmark must contain exactly schema, source_tree_sha256, "
                "summary_sha256, release_metrics_complete and powermetrics_validated"
            )
        if not isinstance(benchmark["schema"], str) or not benchmark["schema"].strip():
            raise ManifestError("manifest.benchmark.schema must be a non-empty string")
        for key in ("source_tree_sha256", "summary_sha256"):
            digest = benchmark[key]
            if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
                raise ManifestError(f"manifest.benchmark.{key} must be 64 hexadecimal characters")
        for key in ("release_metrics_complete", "powermetrics_validated"):
            if type(benchmark[key]) is not bool:
                raise ManifestError(f"manifest.benchmark.{key} must be a boolean")
    if "files" not in manifest or not isinstance(manifest["files"], list):
        raise ManifestError("manifest.files must be a list")

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    bundles: set[str] = set()
    for index, raw_entry in enumerate(manifest["files"]):
        if not isinstance(raw_entry, Mapping):
            raise ManifestError(f"files[{index}] must be an object")
        if set(raw_entry) != _ENTRY_KEYS:
            raise ManifestError(
                f"files[{index}] must contain exactly path, sha256 and size"
            )
        try:
            relative_path = _validate_relative_path(raw_entry["path"])
        except ManifestError as error:
            raise ManifestError(f"files[{index}]: {error}") from error
        if relative_path in seen:
            raise ManifestError(f"duplicate file path: {relative_path!r}")
        seen.add(relative_path)

        digest = raw_entry["sha256"]
        if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
            raise ManifestError(
                f"files[{index}].sha256 must be 64 hexadecimal characters"
            )
        size = raw_entry["size"]
        if type(size) is not int or size < 0:
            raise ManifestError(f"files[{index}].size must be a non-negative integer")

        # Un .aimodel est un répertoire, jamais une entrée de fichier elle-même.
        if relative_path.split("/")[-1].endswith(".aimodel"):
            raise ManifestError(
                f".aimodel bundle path must be a directory: {relative_path!r}"
            )
        bundles.update(_bundle_roots_for_file(relative_path))
        entries.append({"path": relative_path, "sha256": digest, "size": size})

    for bundle in sorted(bundles):
        for filename in _REQUIRED_BUNDLE_FILES:
            required = f"{bundle}/{filename}"
            if required not in seen:
                raise ManifestError(
                    f"bundle {bundle!r} must declare required file {filename!r}"
                )
    return entries, bundles


def _hash_file_and_size(path: Path) -> tuple[str, int]:
    """Hash un fichier par blocs et compte les octets réellement lus."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(_READ_SIZE)
            if not block:
                break
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Retourne le SHA256 hexadécimal d'un fichier, lu par blocs."""
    return _hash_file_and_size(Path(path))[0]


def make_file_entry(root: str | os.PathLike[str], relative_path: str) -> dict[str, Any]:
    """Construit une entrée de manifeste pour un fichier de staging.

    Cette fonction est destinée à un futur outil de packaging.  Elle applique les
    mêmes règles lexicales que le vérificateur et ne résout pas les symlinks.
    """
    relative_path = _validate_relative_path(relative_path)
    path = _path_from_relative(Path(root), relative_path)
    try:
        digest, size = _hash_file_and_size(path)
    except OSError as error:
        raise AssetVerificationError(f"cannot read file {relative_path!r}") from error
    return {"path": relative_path, "sha256": digest, "size": size}


def _verify_entry(root: Path, entry: Mapping[str, Any]) -> None:
    relative_path = entry["path"]
    path = _path_from_relative(root, relative_path)
    try:
        file_stat = path.stat()
    except OSError as error:
        raise AssetVerificationError(
            f"missing declared file: {relative_path}"
        ) from error
    if not stat.S_ISREG(file_stat.st_mode):
        raise AssetVerificationError(
            f"declared path is not a regular file: {relative_path}"
        )
    try:
        actual_digest, actual_size = _hash_file_and_size(path)
    except OSError as error:
        raise AssetVerificationError(
            f"cannot read declared file: {relative_path}"
        ) from error
    if actual_size != entry["size"]:
        raise AssetVerificationError(
            f"size mismatch for {relative_path}: expected {entry['size']}, got {actual_size}"
        )
    expected_digest = entry["sha256"].lower()
    if not hmac.compare_digest(actual_digest, expected_digest):
        raise AssetVerificationError(f"SHA256 mismatch for {relative_path}")


def _inside_aimodel(relative_path: str) -> bool:
    parts = relative_path.split("/")
    return any(part.endswith(".aimodel") for part in parts[:-1])


def _scan_aimodel_content(root: Path) -> tuple[set[str], set[str]]:
    """Retourne les fichiers et racines de bundles présents sur le disque.

    Les parcours utilisent des chemins logiques relatifs à ``root``.  Les symlinks
    de répertoires sont suivis avec détection de cycles, mais leur cible résolue
    n'est jamais comparée à la racine : cela conserve le comportement des caches HF
    dont les fichiers sont des symlinks vers des blobs externes.
    """
    files: set[str] = set()
    bundles: set[str] = set()

    def walk(
        directory: Path, prefix: str, ancestors: frozenset[tuple[int, int]]
    ) -> None:
        try:
            directory_stat = directory.stat()
            identity = (directory_stat.st_dev, directory_stat.st_ino)
            if identity in ancestors:
                raise AssetVerificationError(
                    f"directory symlink cycle in snapshot at {prefix or '.'!r}"
                )
            with os.scandir(directory) as iterator:
                children = sorted(iterator, key=lambda child: child.name)
        except AssetVerificationError:
            raise
        except OSError as error:
            raise AssetVerificationError(
                f"cannot scan snapshot directory {prefix or '.'!r}"
            ) from error

        next_ancestors = ancestors | {identity}
        for child in children:
            relative = f"{prefix}/{child.name}" if prefix else child.name
            # snapshot_download stores bookkeeping here, sometimes mirroring
            # .aimodel directory names. It is not model payload. Do not prune
            # any other hidden directory or anything inside a real bundle.
            if relative == _HF_HUB_METADATA_DIR or relative.startswith(
                _HF_HUB_METADATA_DIR + "/"
            ):
                continue
            try:
                is_directory = child.is_dir(follow_symlinks=True)
            except OSError as error:
                raise AssetVerificationError(
                    f"cannot inspect snapshot entry {relative!r}"
                ) from error
            if is_directory:
                if child.name.endswith(".aimodel"):
                    bundles.add(relative)
                walk(Path(child.path), relative, next_ancestors)
            elif _inside_aimodel(relative):
                # Les symlinks vers des fichiers (y compris hors de root) sont des fichiers
                # logiques du bundle et doivent donc être déclarés et vérifiés.
                files.add(relative)

    walk(root, "", frozenset())
    return files, bundles


def verify_snapshot(
    root: str | os.PathLike[str], manifest: Mapping[str, Any]
) -> VerifiedSnapshot:
    """Vérifie le schéma, chaque empreinte et l'exhaustivité des bundles.

    Seuls les fichiers situés dans des répertoires ``.aimodel`` sont soumis à la
    détection de fichiers non déclarés.  ``manifest.json`` n'a pas à s'auto-hacher :
    il peut être absent de ``files`` sans erreur.
    """
    entries, declared_bundles = _validate_manifest(manifest)
    root_path = Path(root)
    if not root_path.is_dir():
        raise AssetVerificationError("snapshot root is not a directory")

    declared_paths = {entry["path"] for entry in entries}
    for entry in entries:
        _verify_entry(root_path, entry)

    disk_files, disk_bundles = _scan_aimodel_content(root_path)
    extra_files = sorted(disk_files - declared_paths)
    if extra_files:
        raise AssetVerificationError(
            "undeclared file(s) in .aimodel bundle(s): " + ", ".join(extra_files)
        )
    undeclared_bundles = sorted(disk_bundles - declared_bundles)
    if undeclared_bundles:
        raise AssetVerificationError(
            "undeclared .aimodel bundle(s): " + ", ".join(undeclared_bundles)
        )

    return VerifiedSnapshot(
        root=root_path,
        manifest=copy.deepcopy(dict(manifest)),
        files=tuple(copy.deepcopy(entry) for entry in entries),
    )


def _read_manifest(root: Path) -> tuple[bytes, Mapping[str, Any]]:
    try:
        payload = (root / _MANIFEST_NAME).read_bytes()
    except OSError as error:
        raise ManifestError("cannot read manifest.json") from error
    try:
        manifest = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManifestError("manifest.json is not valid UTF-8 JSON") from error
    _validate_manifest(manifest)
    return payload, manifest


def _check_manifest_sha256(payload: bytes, expected: Any) -> None:
    if not isinstance(expected, str) or _SHA256_RE.fullmatch(expected) is None:
        raise ManifestError("manifest_sha256 must be 64 hexadecimal characters")
    actual = hashlib.sha256(payload).hexdigest()
    if not hmac.compare_digest(actual, expected.lower()):
        raise ManifestError("manifest SHA256 mismatch")


def download_and_verify(
    repo_id: str,
    *,
    revision: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    local_dir: str | os.PathLike[str] | None = None,
    token: str | None = None,
    manifest_sha256: str | None = None,
) -> VerifiedSnapshot:
    """Télécharge d'abord le manifeste, puis seulement les fichiers déclarés.

    Le manifeste est relu après le second appel et comparé à la première version.
    Le token est transmis à ``snapshot_download`` mais n'est jamais journalisé ni
    inclus dans les messages de ce module.
    """
    # Import paresseux : les utilisateurs de verify_snapshot n'ont pas besoin du
    # client HF, et les tests peuvent fournir un faux module sans réseau.
    from huggingface_hub import snapshot_download

    common_kwargs = {
        "revision": revision,
        "cache_dir": cache_dir,
        "local_dir": local_dir,
        "token": token,
    }
    first_root = Path(
        snapshot_download(
            repo_id,
            allow_patterns=[_MANIFEST_NAME],
            **common_kwargs,
        )
    )
    first_payload, first_manifest = _read_manifest(first_root)
    if manifest_sha256 is not None:
        # Vérifie l'empreinte avant de télécharger les gros fichiers.
        _check_manifest_sha256(first_payload, manifest_sha256)
    first_entries, _ = _validate_manifest(first_manifest)

    allow_patterns = [_MANIFEST_NAME] + [entry["path"] for entry in first_entries]
    second_root = Path(
        snapshot_download(
            repo_id,
            allow_patterns=allow_patterns,
            **common_kwargs,
        )
    )
    second_payload, second_manifest = _read_manifest(second_root)
    if first_payload != second_payload or first_manifest != second_manifest:
        raise ManifestError("manifest.json changed between download phases")
    if manifest_sha256 is not None:
        _check_manifest_sha256(second_payload, manifest_sha256)
    return verify_snapshot(second_root, second_manifest)


def _snapshot_paths(snapshot: VerifiedSnapshot) -> set[str]:
    """Extrait les chemins vérifiés, y compris pour un mapping path -> entrée."""
    raw_files = snapshot.files
    if isinstance(raw_files, Mapping):
        raw_files = list(raw_files.values())
    paths: set[str] = set()
    try:
        for entry in raw_files:
            if isinstance(entry, Mapping):
                path = entry.get("path")
            elif isinstance(entry, str):
                # Tolère une construction manuelle simple sans changer le format produit
                # par verify_snapshot.
                path = entry
            else:
                path = None
            if not isinstance(path, str):
                raise AssetVerificationError("invalid verified file entry")
            paths.add(_validate_relative_path(path))
    except ManifestError as error:
        raise AssetVerificationError("invalid verified file path") from error
    return paths


async def load_aimodel(
    snapshot: VerifiedSnapshot,
    relative_path: str,
    *,
    loader: Any = None,
    **kwargs: Any,
) -> Any:
    """Charge un bundle ``.aimodel`` seulement s'il est déclaré et vérifié.

    ``loader`` est un point d'injection pour les tests.  Il ne contourne ni la
    validation lexicale ni les contrôles d'appartenance au snapshot.  Si le loader
    retourne un awaitable, il est attendu ; sinon sa valeur est retournée telle
    quelle.
    """
    try:
        relative_path = _validate_relative_path(relative_path)
    except ManifestError as error:
        raise AssetVerificationError("invalid .aimodel path") from error
    if not relative_path.endswith(".aimodel"):
        raise AssetVerificationError("load_aimodel expects a .aimodel directory")

    # Revalide le manifeste sans relire les gros fichiers.  Le snapshot est censé
    # provenir de verify_snapshot ; cette comparaison empêche aussi un loader de
    # test d'utiliser un chemin absent des entrées vérifiées.
    manifest_entries, declared_bundles = _validate_manifest(snapshot.manifest)
    manifest_paths = {entry["path"] for entry in manifest_entries}
    verified_paths = _snapshot_paths(snapshot)
    if verified_paths != manifest_paths:
        raise AssetVerificationError(
            "verified files do not match the snapshot manifest"
        )
    if relative_path not in declared_bundles:
        raise AssetVerificationError(f"undeclared .aimodel bundle: {relative_path}")
    required = {f"{relative_path}/{name}" for name in _REQUIRED_BUNDLE_FILES}
    if not required.issubset(verified_paths):
        raise AssetVerificationError(f"incomplete verified bundle: {relative_path}")

    path = _path_from_relative(Path(snapshot.root), relative_path)
    if not path.is_dir():
        raise AssetVerificationError(f"verified bundle is missing: {relative_path}")

    if loader is None:
        # Surtout ne pas importer coreai pour les tests avec loader injecté.
        from coreai.runtime import AIModel

        loader = AIModel.load
    result = loader(str(path), **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result
