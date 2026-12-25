#!/usr/bin/env python3
"""Construit et vérifie un manifest.json pour une staging root Hugging Face.

Les arguments fichiers peuvent être des fichiers ou des répertoires (notamment
des bundles .aimodel), relatifs à --root. Tous les fichiers des répertoires sont
inclus récursivement. La staging root ne doit contenir que les bundles destinés
à la publication : tout bundle .aimodel non déclaré fait échouer la vérification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.hf_assets import make_file_entry, sha256_file, verify_snapshot  # noqa: E402


def _relative(value: str) -> str:
    if not value or "\\" in value or "\x00" in value:
        raise ValueError(f"chemin relatif invalide: {value!r}")
    parts = value.split("/")
    if value.startswith("/") or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"chemin non canonique: {value!r}")
    if Path(value).is_absolute() or (parts[0].endswith(":") and len(parts[0]) == 2):
        raise ValueError(f"chemin absolu interdit: {value!r}")
    return value


def _expand_files(root: Path, values: list[str]) -> list[str]:
    files: set[str] = set()
    for value in values:
        relative = _relative(value)
        path = root.joinpath(*relative.split("/"))
        if path.is_dir():
            for child in path.rglob("*"):
                if child.is_file():
                    files.add(child.relative_to(root).as_posix())
        elif path.is_file():
            files.add(relative)
        else:
            raise FileNotFoundError(f"entrée absente: {relative}")
    if not files:
        raise ValueError("aucun fichier à manifester")
    return sorted(files)


def _pairs(values: list[str], label: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values:
        key, separator, item = value.partition("==")
        if not separator or not key or not item or key in result:
            raise ValueError(f"{label} attend des valeurs UNIQUE==VALEUR: {value!r}")
        result[key] = item
    return result


def _source_files(values: list[str]) -> list[dict[str, str]]:
    entries = []
    seen = set()
    for value in values:
        relative, separator, digest = value.partition("=")
        relative = _relative(relative)
        if (
            not separator
            or len(digest) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in digest)
            or relative in seen
        ):
            raise ValueError(f"--source-file-sha256 invalide: {value!r}")
        seen.add(relative)
        entries.append({"path": relative, "sha256": digest.lower()})
    return entries


def _benchmark_summary(path: Path) -> dict:
    """Extrait les métadonnées du benchmark sans les déclarer à la main."""
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("benchmark summary must be a JSON object")
    schema = document.get("schema")
    source_tree = document.get("source_tree_sha256")
    complete = document.get("release_metrics_complete")
    if not isinstance(schema, str) or not schema.strip():
        raise ValueError("benchmark summary.schema is required")
    if (
        not isinstance(source_tree, str)
        or len(source_tree) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in source_tree)
    ):
        raise ValueError("benchmark summary.source_tree_sha256 is invalid")
    if type(complete) is not bool:
        raise ValueError("benchmark summary.release_metrics_complete must be a boolean")
    powermetrics = document.get("powermetrics") or {}
    return {
        "schema": schema,
        "source_tree_sha256": source_tree.lower(),
        "summary_sha256": sha256_file(path),
        "release_metrics_complete": complete,
        "powermetrics_validated": (
            powermetrics.get("parsed") is True
            and powermetrics.get("alignment_valid") is True
        ),
    }


def _bundle_roots(entries: list[dict]) -> set[str]:
    bundles = set()
    for entry in entries:
        parts = entry["path"].split("/")
        for index, part in enumerate(parts[:-1]):
            if part.endswith(".aimodel"):
                bundles.add("/".join(parts[: index + 1]))
    return bundles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="staging root HF")
    parser.add_argument("--output", type=Path, required=True, help="manifest.json à écrire")
    parser.add_argument("--source-repo", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--tag", required=True, help="tag GitHub de la release ou RC")
    parser.add_argument(
        "--benchmark-summary",
        type=Path,
        help="summary.json dont le schéma, le source tree, le SHA256 et les statuts sont copiés",
    )
    parser.add_argument(
        "--runtime",
        action="append",
        default=[],
        metavar="PAQUET==VERSION",
        help="version validée, répétez l'option pour chaque paquet",
    )
    parser.add_argument(
        "--source-file-sha256",
        action="append",
        default=[],
        metavar="FICHIER=SHA256",
        help="empreinte d'un fichier du modèle source, option répétable",
    )
    parser.add_argument("files", nargs="+", help="fichiers ou répertoires relatifs à --root")
    args = parser.parse_args()

    try:
        if not args.root.is_dir():
            raise ValueError("--root n'est pas un répertoire")
        runtime = _pairs(args.runtime, "--runtime")
        if not runtime:
            raise ValueError("au moins un --runtime PAQUET==VERSION est requis")
        files = _expand_files(args.root, args.files)
        source_model = {
            "repo_id": args.source_repo,
            "revision": args.source_revision,
        }
        source_files = _source_files(args.source_file_sha256)
        if source_files:
            source_model["files"] = source_files
        manifest = {
            "format_version": 1,
            "source_model": source_model,
            "runtime": runtime,
            "tag": args.tag,
            "files": [make_file_entry(args.root, relative) for relative in files],
        }
        if args.benchmark_summary is not None:
            manifest["benchmark"] = _benchmark_summary(args.benchmark_summary)
        verify_snapshot(args.root, manifest)
        payload = (
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(payload)
    except (OSError, ValueError) as error:
        parser.exit(1, f"erreur: {error}\n")

    print(
        f"manifeste vérifié: {len(files)} fichiers, "
        f"{len(_bundle_roots(manifest['files']))} bundles .aimodel"
    )
    print(f"SHA256 manifest.json: {hashlib.sha256(payload).hexdigest()}")


if __name__ == "__main__":
    main()
