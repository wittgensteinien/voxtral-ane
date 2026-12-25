"""Consolide la matrice d'attribution encodeur/décodeur en un rapport Markdown.

Lit tools.paths.attribution_dir() (variable VOXTRAL_ATTRIBUTION_DIR, sinon le
corpus persistant voxtral-generalization de l'utilisateur), ou --root :
- features/<clip>/encoder_report.json, audio_embeds_{hf,ane}.npy
- features/<clip>/hf_teacher_logits.npy, ane_logits_{hfembeds,aneembeds}.npy
- textes : hf-mps/<clip>/hf_text.txt, ane/pal4/<clip>/text.txt,
  injected-hf-enc/pal4/<clip>/text.txt, gain-control/<clip>/<variant>/text.txt
- manifest.json pour les vérités terrain

Usage : python3 eval/summarize_attribution.py --output \
    benchmarks/validation/generalization/attribution.md
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from tools.paths import attribution_dir  # noqa: E402

from eval.compute_validation_metrics import normalize_text, rate_metrics  # noqa: E402

CLIPS = ["test_fr", "gen_en_02", "gen_en_03"]
VARIANTS = [
    ("ANE (chaîne complète)", "ane/pal4"),
    ("decodeur + features HF", "injected-hf-enc/pal4"),
    ("injection embeds ANE (témoin)", "gain-control/{clip}/ane-unscaled"),
    ("features HF × gain k", "gain-control/{clip}/hf-scaled"),
    ("embeds ANE ÷ k (gain corrigé)", "gain-control/{clip}/ane-gain-corrected"),
]


def logits_metrics(hf, ane):
    n = min(len(hf), len(ane))
    h, a = hf[:n].astype(np.float32), ane[:n].astype(np.float32)
    agree = (h.argmax(-1) == a.argmax(-1))
    cos = (a * h).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(h, axis=-1), 1e-9)
    part = np.partition(h, -2, axis=-1)
    margins = part[:, -1] - part[:, -2]
    return {
        "n": int(n), "agree": float(agree.mean()), "n_agree": int(agree.sum()),
        "cos_min": float(cos.min()), "cos_mean": float(cos.mean()),
        "disagreements": np.where(~agree)[0].tolist(),
        "margin_median": float(np.median(margins)),
        "n_margin_lt1": int((margins < 1).sum()),
        "n_margin_lt2": int((margins < 2).sum()),
        "n_margin_lt3": int((margins < 3).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path,
                    default=attribution_dir())
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    man = json.loads((root / "manifest.json").read_text())

    lines = [
        "# Attribution encodeur vs décodeur — mesures teacher-forced et injection",
        "",
        "Clips discriminants `gen_en_02` / `gen_en_03` (FLEURS, hors domaine) et baseline",
        "in-domain `test_fr`. Décodeur pal4 group32, embeds HF produits par `hf_reference.py`,",
        "logits HF teacher-forced par `hf_teacher_logits.py`, chaîne ANE par `ane_teacher_logits.py`.",
        "",
        "## 1. Encodeur ANE vs encodeur HF (mêmes features mel)",
        "",
        "| Clip | n | cos min | cos moy | erreur rel. L2 | ratio norme ANE/HF | positions cos<0,99 |",
        "|---|---|---|---|---|---|---|",
    ]
    data = {}
    for clip in CLIPS:
        f = root / "features" / clip
        rep_p = f / "encoder_report.json"
        if not rep_p.exists():
            continue
        rep = json.loads(rep_p.read_text())
        hf = np.load(f / "audio_embeds_hf.npy")[0].astype(np.float32)
        ane = np.load(f / "audio_embeds_ane.npy")[0].astype(np.float32)
        n = hf.shape[0]
        ratio = (np.linalg.norm(ane[:n], axis=-1) /
                 np.maximum(np.linalg.norm(hf, axis=-1), 1e-9))
        data[clip] = {"encoder": rep, "norm_ratio_mean": float(ratio.mean()),
                      "norm_ratio_median": float(np.median(ratio))}
        lines.append(
            f"| {clip} | {rep['n_compared']} | {rep['cos_min']:.4f} | {rep['cos_mean']:.4f} "
            f"| {rep['rel_l2']:.4f} | {ratio.mean():.3f} (méd {np.median(ratio):.3f}) "
            f"| {rep['n_cos_below_0.99']} |"
        )

    lines += [
        "",
        "## 2. Décodeur pal4 teacher-forced vs logits HF",
        "",
        "| Clip | embeds | argmax identiques | cos min | cos moy | désaccords |",
        "|---|---|---|---|---|---|",
    ]
    for clip in CLIPS:
        f = root / "features" / clip
        hf_p = f / "hf_teacher_logits.npy"
        if not hf_p.exists():
            continue
        hf = np.load(hf_p)
        for tag, label in [("hfembeds", "HF (décodeur seul)"), ("aneembeds", "ANE (chaîne complète)")]:
            p = f / f"ane_logits_{tag}.npy"
            if not p.exists():
                continue
            m = logits_metrics(hf, np.load(p))
            data.setdefault(clip, {}).setdefault("logits", {})[tag] = m
            lines.append(
                f"| {clip} | {label} | {m['n_agree']}/{m['n']} ({m['agree']*100:.2f} %) "
                f"| {m['cos_min']:.4f} | {m['cos_mean']:.5f} | {m['disagreements'][:6]} |"
            )

    lines += [
        "",
        "## 3. Marges de décision HF (top1 − top2)",
        "",
        "| Clip | n | marge médiane | positions marge < 1 | < 2 | < 3 |",
        "|---|---|---|---|---|---|",
    ]
    for clip in CLIPS:
        f = root / "features" / clip
        hf_p = f / "hf_teacher_logits.npy"
        if not hf_p.exists():
            continue
        hf = np.load(hf_p).astype(np.float32)
        part = np.partition(hf, -2, axis=-1)
        m = part[:, -1] - part[:, -2]
        lines.append(
            f"| {clip} | {len(hf)} | {np.median(m):.2f} | {int((m<1).sum())} "
            f"| {int((m<2).sum())} | {int((m<3).sum())} |"
        )

    lines += [
        "",
        "## 4. Décodage greedy réel : textes et WER",
        "",
        "| Clip | Variante | WER vérité | WER vs HF | Texte |",
        "|---|---|---|---|---|",
    ]
    for clip in CLIPS:
        if clip == "test_fr":
            gt = normalize_text("Bonjour, ceci est un test de transcription audio sur le neural angine.")
        else:
            gt = normalize_text(man["clips"][clip]["transcript"])
        hf_text_p = root / "hf-mps" / clip / "hf_text.txt"
        hf_text = normalize_text(hf_text_p.read_text()) if hf_text_p.exists() else ""
        for label, rel in VARIANTS:
            p = root / rel.format(clip=clip) / "text.txt"
            if not p.exists():
                continue
            txt = normalize_text(p.read_text())
            wer_gt = rate_metrics(gt, txt)["wer"]
            wer_hf = rate_metrics(hf_text, txt)["wer"] if hf_text else float("nan")
            data.setdefault(clip, {}).setdefault("texts", {})[label] = {
                "wer_gt": wer_gt, "wer_hf": wer_hf, "text": txt,
            }
            lines.append(
                f"| {clip} | {label} | {wer_gt*100:.1f} % | {wer_hf*100:.1f} % "
                f"| {txt[:70]}{'…' if len(txt) > 70 else ''} |"
            )
        if hf_text:
            lines.append(
                f"| {clip} | **Référence HF** | {rate_metrics(gt, hf_text)['wer']*100:.1f} % "
                f"| — | {hf_text[:70]}{'…' if len(hf_text) > 70 else ''} |"
            )

    lines += [
        "",
        "## 5. Conclusions",
        "",
        "- **Encodeur** : la signature ANE/HF (cos moy ≈ 0,996, erreur relative L2 ≈ 0,22,",
        "  norme ≈ 1,2×) est **identique in-domain et hors domaine**, y compris les positions",
        "  les plus déviantes (2, 7, 12). Elle existe donc sur `test_fr` où la transcription",
        "  est pourtant exacte : elle ne suffit pas à expliquer les erreurs hors domaine.",
        "- **Injection** : fournir les features HF au décodeur pal4 ne rétablit pas le texte HF",
        "  (`gen_en_02` : texte identique à la chaîne ANE ; `gen_en_03` : quelques mots changent",
        "  mais l'erreur demeure). Le biais de gain corrigé (embeds ANE ÷ k) ne change rien non",
        "  plus sur `gen_en_02` ; sur `gen_en_03` il provoque une boucle de tokens d'attente,",
        "  signe de la sensibilité du greedy plus que d'un effet de gain systématique.",
        "- **Décodeur** : en teacher-forced, la fidélité pal4 est du même ordre in/out domain",
        "  (cos moy 0,9998 partout ; argmax 99,1 % in-domain, 97,5–99,4 % hors domaine).",
        "  Les désaccords sont des swaps de quasi-égalités, pas une dérive des logits.",
        "- **Greedy** : hors domaine, les positions à faible marge sont 2–3× plus nombreuses ;",
        "  un seul swap de token suffit à faire diverger toute la suite. C'est le mécanisme",
        "  dominant des écarts de WER observés, pas une perte de précision catastrophique.",
        "- **Reste à mesurer** : témoin fp16 et group8 sur les mêmes clips, et batch de 40 clips",
        "  pour la métrique de décision statistique (voir `README.md` et `metrics.md`).",
        "",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    (args.output.parent / "attribution.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str))
    print(f"écrit : {args.output}")
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    main()
