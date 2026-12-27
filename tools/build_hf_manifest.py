#!/usr/bin/env python3
"""Build and verify a manifest.json for a Hugging Face staging root.

File arguments may be files or directories (including .aimodel bundles),
relative to --root. All files inside directories are included recursively.
The staging root must contain only the bundles intended for publication:
any undeclared .aimodel bundle causes verification to fail.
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
        raise ValueError(f"invalid relative path: {value!r}")
    parts = value.split("/")
    if value.startswith("/") or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"non-canonical path: {value!r}")
    if Path(value).is_absolute() or (parts[0].endswith(":") and len(parts[0]) == 2):
        raise ValueError(f"absolute path forbidden: {value!r}")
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
            raise FileNotFoundError(f"missing entry: {relative}")
    if not files:
        raise ValueError("no files to include in manifest")
    return sorted(files)


def _pairs(values: list[str], label: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values:
        key, separator, item = value.partition("==")
        if not separator or not key or not item or key in result:
            raise ValueError(f"{label} expects UNIQUE==VALUE entries: {value!r}")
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
            raise ValueError(f"invalid --source-file-sha256: {value!r}")
        seen.add(relative)
        entries.append({"path": relative, "sha256": digest.lower()})
    return entries


def _benchmark_summary(path: Path) -> dict:
    """Extract benchmark metadata without declaring it by hand."""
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
    parser.add_argument("--root", type=Path, required=True, help="HF staging root")
    parser.add_argument("--output", type=Path, required=True, help="manifest.json path to write")
    parser.add_argument("--source-repo", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--tag", required=True, help="GitHub release or RC tag")
    parser.add_argument(
        "--benchmark-summary",
        type=Path,
        help="summary.json whose schema, source tree, SHA256, and statuses are copied",
    )
    parser.add_argument(
        "--runtime",
        action="append",
        default=[],
        metavar="PACKAGE==VERSION",
        help="validated version, repeat the option for each package",
    )
    parser.add_argument(
        "--source-file-sha256",
        action="append",
        default=[],
        metavar="FILE=SHA256",
        help="SHA256 digest of a source model file, repeatable option",
    )
    parser.add_argument("files", nargs="+", help="files or directories relative to --root")
    args = parser.parse_args()

    try:
        if not args.root.is_dir():
            raise ValueError("--root is not a directory")
        runtime = _pairs(args.runtime, "--runtime")
        if not runtime:
            raise ValueError("at least one --runtime PACKAGE==VERSION is required")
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
        parser.exit(1, f"error: {error}\n")

    print(
        f"manifest verified: {len(files)} files, "
        f"{len(_bundle_roots(manifest['files']))} .aimodel bundles"
    )
    print(f"SHA256 manifest.json: {hashlib.sha256(payload).hexdigest()}")


if __name__ == "__main__":
    main()
