"""Compare les transcriptions d'audios longs : segmenté vs direct vs référence HF.

Lit :
- <root>/ane-segmented/<config>/<clip>/ (text.txt, timing.json, segments.json)
- <root>/ane/<config>/<clip>/          (sorties directes, si présentes)
- <root>/hf-mps/<clip>/                (références HF)
- <root>/manifest.json                 (vérités terrain)

Une fusion signalée non fiable (`fusion_reliable = false`, avertissements dans
segments.json) est une concaténation directe susceptible de dupliquer ou perdre des
mots : son WER est affiché mais **exclu des conclusions**.

Usage :
  python3 eval/summarize_long_segmented.py \
      --config pal4 \
      --output benchmarks/validation/long-segmented.md

--root vaut par défaut tools.paths.validation_dir() (VOXTRAL_VALIDATION_DIR,
sinon <work_dir>/voxtral-validation).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.paths import validation_dir  # noqa: E402

from eval.compute_validation_metrics import normalize_text, rate_metrics  # noqa: E402

CLIPS = ["fr_long_24", "en_long_35", "en_long_58"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=validation_dir())
    ap.add_argument("--config", default="pal4")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root, cfg = args.root, args.config

    man = json.loads((root / "manifest.json").read_text())
    rows = []
    for clip in CLIPS:
        seg_dir = root / "ane-segmented" / cfg / clip
        if not (seg_dir / "text.txt").exists():
            continue
        gt = normalize_text(man["clips"][clip]["transcript"])
        audio = man["clips"][clip]["duration_seconds"]
        hf_txt = normalize_text((root / "hf-mps" / clip / "hf_text.txt").read_text())
        hf_t = json.loads((root / "hf-mps" / clip / "timing.json").read_text())
        seg_txt = normalize_text((seg_dir / "text.txt").read_text())
        seg_t = json.loads((seg_dir / "timing.json").read_text())
        seg_doc = json.loads((seg_dir / "segments.json").read_text())
        warnings = seg_doc["fusion"].get("warnings", [])
        reliable = not warnings
        wall = seg_t.get("wall_total_seconds") or seg_t["wall_seconds"]
        row = {
            "clip": clip, "audio": audio, "reliable": reliable, "warnings": warnings,
            "seams": seg_doc["fusion"]["seams"],
            "seg_wer": rate_metrics(gt, seg_txt)["wer"],
            "seg_cer": rate_metrics(gt, seg_txt)["cer"],
            "seg_vs_hf": rate_metrics(hf_txt, seg_txt)["wer"],
            "seg_total": seg_t["total_seconds"], "seg_wall": wall,
            "seg_rtf": wall / audio, "seg_tokens": seg_t["generated_tokens"],
            "seg_n": seg_t["n_segments"],
            "hf_wer": rate_metrics(gt, hf_txt)["wer"],
            "hf_cer": rate_metrics(gt, hf_txt)["cer"],
            "hf_total": hf_t["generate_seconds"],
        }
        direct = root / "ane" / cfg / clip
        if (direct / "text.txt").exists():
            d_txt = normalize_text((direct / "text.txt").read_text())
            d_t = json.loads((direct / "timing.json").read_text())
            row.update({
                "dir_wer": rate_metrics(gt, d_txt)["wer"],
                "dir_cer": rate_metrics(gt, d_txt)["cer"],
                "dir_total": d_t["total_seconds"],
                "dir_tokens": d_t["generated_tokens"],
                "dir_eq_seg": d_txt == seg_txt,
            })
        rows.append(row)

    lines = [
        "# Audios longs : segmenté (12 s, recouvrement 2 s) vs direct vs HF",
        "",
        f"Config ANE `{cfg}`, spéculatif q8, encodeur 3000. Segments par",
        "`eval/long_chunk_validate.py` (stride 10 s, fusion par recouvrement de mots).",
        "Sorties segmentées : `ane-segmented/<config>/<clip>/` ; directes : `ane/<config>/<clip>/`.",
        "WER/CER contre la vérité terrain ; « vs HF » = contre la référence HF du clip.",
        "",
        "| Clip | Audio | Mode | Fusion fiable | Segments | Tokens | Total (s) | Wall (s) | RTF wall | WER vérité | CER vérité | WER vs HF |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        reliable = "oui" if r["reliable"] else "**non**"
        lines.append(
            f"| {r['clip']} | {r['audio']:.2f} s | segmenté | {reliable} | {r['seg_n']} "
            f"| {r['seg_tokens']} | {r['seg_total']:.2f} | {r['seg_wall']:.1f} "
            f"| {r['seg_rtf']:.3f} | {r['seg_wer']*100:.2f} % | {r['seg_cer']*100:.2f} % "
            f"| {r['seg_vs_hf']*100:.2f} % |"
        )
        lines.append(
            f"| {r['clip']} | {r['audio']:.2f} s | HF direct | — | — | — "
            f"| {r['hf_total']:.2f} | — | — | {r['hf_wer']*100:.2f} % "
            f"| {r['hf_cer']*100:.2f} % | — |"
        )
        if "dir_wer" in r:
            lines.append(
                f"| {r['clip']} | {r['audio']:.2f} s | **ANE direct** | — | 1 "
                f"| {r['dir_tokens']} | {r['dir_total']:.2f} | — | — "
                f"| {r['dir_wer']*100:.2f} % | {r['dir_cer']*100:.2f} % | — |"
            )

    lines += ["", "## Lecture", ""]
    for r in rows:
        if not r["reliable"]:
            lines.append(
                f"- **{r['clip']}** : fusion **non fiable** ({len(r['warnings'])} couture(s) "
                "signalée(s), concaténation directe) → le WER affiché mesure la fusion, "
                "**pas le modèle**. Texte dupliqué aux jonctions. Ne pas utiliser ce "
                "résultat pour juger la qualité."
            )
            for w in r["warnings"]:
                lines.append(f"  - {w}")
        else:
            lines.append(
                f"- **{r['clip']}** : fusion fiable ({len(r['seams'])} coutures). "
                f"WER segmenté {r['seg_wer']*100:.2f} % contre HF direct "
                f"{r['hf_wer']*100:.2f} %, écart vs HF {r['seg_vs_hf']*100:.2f} %, "
                f"RTF wall {r['seg_rtf']:.2f}."
            )
        if "dir_wer" in r:
            lines.append(
                f"  Direct possible sur ce clip : {r['dir_total']:.2f} s contre "
                f"{r['seg_total']:.2f} s segmenté (**{r['seg_total']/r['dir_total']:.2f}× plus "
                f"rapide**), {r['dir_tokens']} tokens contre {r['seg_tokens']} (le recouvrement "
                f"re-transcrit ~20 % d'audio), WER direct {r['dir_wer']*100:.2f} %. "
                f"Textes direct et segmenté identiques : {r['dir_eq_seg']}."
            )
        else:
            lines.append("  Pas de direct possible : mel au-delà de t-mel 3000.")
    lines += [
        "",
        "- Coût de la segmentation : +20 % d'audio à cause du recouvrement, plus un",
        "  chargement, un prefill et un passage encodeur par segment. À réserver aux",
        "  audios qui ne tiennent pas en une passe encodeur, et **toujours vérifier",
        "  `fusion_reliable`** avant d'interpréter un WER.",
        "",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(f"écrit : {args.output}")
    print("\n".join(lines[-14:]))


if __name__ == "__main__":
    main()
