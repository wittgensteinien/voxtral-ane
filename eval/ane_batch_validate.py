#!/usr/bin/env python3
"""Exécute séquentiellement transcribe_ane.py sur un manifeste de validation."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.paths import validation_dir  # noqa: E402

CONFIGS = {
    "pal4": [
        "assets/ane/pal4/chunk0/decoder.aimodel",
        "assets/ane/pal4/chunk1/decoder.aimodel",
    ],
    "fp16": [
        "assets/ane/fp16/chunk0/decoder.aimodel",
        "assets/ane/fp16/chunk1/decoder.aimodel",
        "assets/ane/fp16/chunk2/decoder.aimodel",
        "assets/ane/fp16/chunk3/decoder.aimodel",
    ],
    "group8": [
        "assets/ane/group8/chunk0/decoder.aimodel",
        "assets/ane/group8/chunk1/decoder.aimodel",
    ],
    "pal4-q64": [
        "assets/ane/pal4-q64/chunk0/decoder.aimodel",
        "assets/ane/pal4-q64/chunk1/decoder.aimodel",
    ],
}
DEFAULT_PREFILL = {"pal4": 8, "fp16": 8, "pal4-q64": 64, "group8": 8}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=validation_dir() / "manifest.json")
    ap.add_argument("--output-dir", type=Path, default=validation_dir() / "ane")
    ap.add_argument("--encoder", type=Path, default=Path("assets/ane/encoder1600/encoder.aimodel"))
    ap.add_argument("--t-mel", type=int, default=1600)
    ap.add_argument("--configs", nargs="+", choices=tuple(CONFIGS), default=["pal4", "fp16"])
    ap.add_argument("--kind", choices=("short", "long_concatenated", "all"), default="short")
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--spec-draft", type=int, default=32)
    ap.add_argument("--prefill-qlen", type=int, choices=(8, 16, 64), default=None)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--fallback", choices=("none", "auto", "shift", "sample"), default="none",
                    help="repli du nouveau pipeline ; none préserve les benchmarks historiques")
    ap.add_argument("--fallback-shift-ms", type=int, default=120)
    ap.add_argument("--fallback-temperatures", type=str, default="0.2,0.4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=900, help="timeout par run en secondes")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    selected = []
    for name, clip in manifest["clips"].items():
        if args.names is not None and name not in args.names:
            continue
        if args.kind != "all" and clip["kind"] != args.kind:
            continue
        selected.append((name, clip))
    if not selected:
        raise ValueError("Aucun clip sélectionné")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["USE_OS_COREAI"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    def save_results():
        latest = {(item.get("config"), item.get("clip")): item for item in results}
        results_path.write_text(json.dumps(list(latest.values()), ensure_ascii=False, indent=2, allow_nan=False))

    def asset_path(value):
        path = Path(value)
        return path if path.is_absolute() else ROOT / path

    available = {k: v for k, v in CONFIGS.items()
                 if all(asset_path(p).exists() for p in v)}
    if not asset_path(args.encoder).exists():
        raise FileNotFoundError(f"encodeur absent: {args.encoder}")
    lm_head_path = ROOT / "assets/ane/lmhead/lmhead.aimodel"
    if not lm_head_path.exists():
        raise FileNotFoundError(f"lm_head absent: {lm_head_path}")
    missing = [c for c in args.configs if c not in available]
    if missing:
        print(f"configs ignorées (assets absents, à ré-exporter) : {missing}", flush=True)
    args.configs = [c for c in args.configs if c in available]
    if not args.configs:
        raise SystemExit("aucune config utilisable : assets absents")

    for config in args.configs:
        prefill_qlen = args.prefill_qlen or DEFAULT_PREFILL[config]
        for name, clip in selected:
            out_dir = args.output_dir / config / name
            out_dir.mkdir(parents=True, exist_ok=True)
            if args.skip_existing and (out_dir / "timing.json").exists() and (out_dir / "text.txt").exists():
                timing = json.loads((out_dir / "timing.json").read_text())
                results.append({"config": config, "clip": name, "skipped": True, **timing})
                print(f"SKIP {config}/{name}", flush=True)
                save_results()
                continue

            # Ne jamais laisser des artefacts d'un run précédent faire croire
            # à une réussite si le nouveau processus crashe.
            for artifact in ("timing.json", "text.txt", "generated_ids.json", "detection.json"):
                stale = out_dir / artifact
                if stale.exists():
                    stale.unlink()

            command = [
                sys.executable,
                "runtime/transcribe_ane.py",
                "--wav", str(args.manifest.parent / clip["wav"]),
                "--encoder", str(args.encoder),
                "--chunks", *CONFIGS[config],
                "--lm-head", "assets/ane/lmhead/lmhead.aimodel",
                "--t-mel", str(args.t_mel),
                "--spec-draft", str(args.spec_draft),
                "--prefill-qlen", str(prefill_qlen),
                "--max-new", str(args.max_new),
                "--fallback", args.fallback,
                "--fallback-shift-ms", str(args.fallback_shift_ms),
                "--fallback-temperatures", args.fallback_temperatures,
                "--seed", str(args.seed),
                "--output-dir", str(out_dir),
            ]
            print(f"RUN {config}/{name} prefill_qlen={prefill_qlen}", flush=True)
            t0 = time.perf_counter()
            returncode = None
            timed_out = False
            with (out_dir / "run.log").open("w") as log:
                try:
                    completed = subprocess.run(
                        command,
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=args.timeout,
                        check=False,
                    )
                    returncode = completed.returncode
                except subprocess.TimeoutExpired:
                    timed_out = True
                    log.write(f"\nTIMEOUT après {args.timeout} s\n")
            wall_s = time.perf_counter() - t0
            timing_path = out_dir / "timing.json"
            timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
            timing.update({
                "config": config,
                "clip": name,
                "prefill_qlen": prefill_qlen,
                "encoder": str(args.encoder),
                "t_mel": args.t_mel,
                "wall_seconds": wall_s,
                "returncode": returncode,
                "timed_out": timed_out,
            })
            timing_path.write_text(json.dumps(timing, ensure_ascii=False, indent=2, allow_nan=False))
            results.append(timing)
            save_results()
            text_path = out_dir / "text.txt"
            excerpt = text_path.read_text()[:160] if text_path.exists() else "<pas de texte>"
            print(f"  rc={returncode} wall={wall_s:.1f}s timeout={timed_out} : {excerpt}", flush=True)

    print(f"Résultats : {results_path}", flush=True)


if __name__ == "__main__":
    main()
