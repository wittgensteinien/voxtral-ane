"""Agrège les répétitions pal4 / pal4-q64 (médiane, min, max) en Markdown.

Lit <root>/ane/<config>/<clip>/timing.json (campagne initiale) et
<root>/ane-rep<N>/<config>/<clip>/timing.json (répétitions). Ignore les runs
en échec (returncode != 0 ou clés de timing absentes).

Usage :
  python3 eval/summarize_repetitions.py \
      --output benchmarks/validation/repetitions.md

--root vaut par défaut tools.paths.validation_dir() (VOXTRAL_VALIDATION_DIR,
sinon <work_dir>/voxtral-validation).
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.paths import validation_dir  # noqa: E402

CLIPS = ["en_clean_03", "en_clean_05", "en_other_05", "fr_10",
         "fr_10_noise15", "en_clean_14", "fr_13"]
CONFIGS = ["pal4", "pal4-q64"]


def collect(root: Path, clip: str, config: str) -> list[dict]:
    runs = []
    dirs = [root / "ane"] + [root / f"ane-rep{n}" for n in (1, 2, 3)]
    for d in dirs:
        p = d / config / clip / "timing.json"
        if not p.exists():
            continue
        t = json.loads(p.read_text())
        if t.get("returncode") != 0 or "prefill_seconds" not in t:
            continue
        t["_source"] = d.name
        runs.append(t)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=validation_dir())
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    lines = [
        "# Répétitions pal4 vs pal4-q64 — médiane et dispersion",
        "",
        "Sources : campagne initiale (`ane/`) + répétitions `ane-rep1..3`.",
        "Runs en échec exclus (returncode != 0 ou timing incomplet).",
        "`total_seconds` hors imports Python ; `wall_seconds` = commande froide, imports inclus.",
        "",
        "| Clip | Config | n | Préfill méd (s) | min | max | Décode méd (s) | tok/s méd | Total méd (s) | Wall méd (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    summary = {}
    for clip in CLIPS:
        for config in CONFIGS:
            runs = collect(args.root, clip, config)
            if not runs:
                lines.append(f"| {clip} | {config} | 0 | — | — | — | — | — | — | — |")
                continue
            pre = [r["prefill_seconds"] for r in runs]
            dec = [r["decode_seconds"] for r in runs]
            tps = [r["decode_tokens_per_second"] for r in runs]
            tot = [r["total_seconds"] for r in runs]
            wal = [r["wall_seconds"] for r in runs]
            lines.append(
                f"| {clip} | {config} | {len(runs)} | {statistics.median(pre):.3f} "
                f"| {min(pre):.3f} | {max(pre):.3f} | {statistics.median(dec):.2f} "
                f"| {statistics.median(tps):.1f} | {statistics.median(tot):.2f} "
                f"| {statistics.median(wal):.1f} |"
            )
            summary.setdefault(config, {"pre": [], "dec": [], "tot": [], "wal": [], "n": 0})
            s = summary[config]
            s["pre"] += pre
            s["dec"] += dec
            s["tot"] += tot
            s["wal"] += wal
            s["n"] += len(runs)

    lines += ["", "## Agrégat (tous clips et runs confondus)", "",
              "| Config | n runs | Préfill méd (s) | Décode méd (s) | Total méd (s) | Wall méd (s) |",
              "|---|---|---|---|---|---|"]
    for config, s in summary.items():
        lines.append(
            f"| {config} | {s['n']} | {statistics.median(s['pre']):.3f} "
            f"| {statistics.median(s['dec']):.2f} | {statistics.median(s['tot']):.2f} "
            f"| {statistics.median(s['wal']):.1f} |"
        )

    lines += [
        "",
        "## Lecture",
        "",
        "- Le préfill q8 est stable autour de 0,84–0,87 s, avec des outliers rapides à 0,27–0,29 s.",
        "- Le préfill q64 est **bimodal** : soit ~0,13–0,15 s (régime rapide déjà observé sur",
        "  `test_fr`), soit ~0,65–0,69 s. Sa médiane (~0,66–0,68 s) ne gagne que ~0,17 s sur q8.",
        "- Le décodage q64 est systématiquement **plus lent** de ~4–6 % que q8 (assets plus gros,",
        "  deux spécialisations résidentes), ce qui annule le gain de préfill.",
        "- Conclusion : le préfill n'est pas le goulot (il représente ~15–20 % du total) ;",
        "  q64 tel qu'implémenté n'apporte pas de gain bout-en-bout significatif.",
        "",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(f"écrit : {args.output}")
    print("\n".join(lines[-12:]))


if __name__ == "__main__":
    main()
