#!/usr/bin/env python3
"""Compare les audio_embeds de l'encodeur ANE vs la référence HF (même mel processeur).

Usage (depuis la racine du projet, avec le python du venv coreai) :
  python tools/compare_encoder.py \
      --mel <clip>/proc_mel.npy --hf-embeds <clip>/audio_embeds_hf.npy \
      --encoder assets/ane/encoder1600/encoder.aimodel --t-mel 1600 \
      --save-ane <clip>/audio_embeds_ane.npy --report <clip>/encoder_report.json

Le mel et les embeds HF sont produits par eval/hf_reference.py --features-only.
"""
import argparse
import asyncio
import importlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

import numpy as np
import torch

# Racine du projet sur sys.path pour les imports qualifiés des paquets canoniques,
# que ce script soit lancé directement ou via un wrapper.
_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

# Paquet canonique export/ importé via importlib.
ex_enc = importlib.import_module("export.export_voxtral_encoder")  # noqa: E402
from tools.paths import DEFAULT_ANE_ASSETS_DIR, DEFAULT_MODEL_DIR  # noqa: E402

from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions  # noqa: E402

SILENCE_MEL = -0.625


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mel", type=Path, required=True, help="proc_mel.npy [128, T_proc]")
    ap.add_argument("--hf-embeds", type=Path, required=True, help="audio_embeds_hf.npy [1, T_tok, 3072]")
    ap.add_argument("--encoder", type=Path,
                    default=DEFAULT_ANE_ASSETS_DIR / "encoder1600" / "encoder.aimodel")
    ap.add_argument("--t-mel", type=int, default=1600)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--save-ane", type=Path, default=None, help="sauvegarde les embeds ANE")
    ap.add_argument("--report", type=Path, default=None, help="rapport JSON")
    args = ap.parse_args()

    torch.set_default_dtype(torch.float16)
    mel = np.load(args.mel)  # [128, T_proc]
    t_proc = mel.shape[1]
    hf = np.load(args.hf_embeds)  # [1, T_tok_hf, 3072]
    t_tok_hf = hf.shape[1]
    print(f"mel processeur: {t_proc} frames | audio_embeds HF: {hf.shape}")

    # pad à droite comme transcribe_ane.py
    mel_np = mel.astype(np.float16)
    if t_proc > args.t_mel:
        raise ValueError(f"mel {t_proc} > T_mel {args.t_mel}")
    if t_proc < args.t_mel:
        pad = np.full((128, args.t_mel - t_proc), SILENCE_MEL, dtype=np.float16)
        mel_np = np.concatenate([mel_np, pad], axis=1)

    audio_cfg, _ = ex_enc.build_encoder_config(args.model_dir)
    t_enc = args.t_mel // 2
    enc_inputs = ex_enc.make_encoder_inputs(
        args.t_mel, t_enc, audio_cfg["rope_parameters"]["rope_theta"],
        audio_cfg["head_dim"], audio_cfg["sliding_window"])
    enc_inputs["input_features"] = torch.from_numpy(mel_np).unsqueeze(0)

    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    ai = await AIModel.load(args.encoder, specialization_options=opts)
    fn = ai.load_function("encode")
    out = await fn(inputs={k: NDArray(v.numpy()) for k, v in enc_inputs.items()}, state={})
    ane = out["audio_embeds"].numpy().astype(np.float32)  # [1, T_tok_ane, 3072]
    print(f"audio_embeds ANE: {ane.shape}")
    if args.save_ane:
        args.save_ane.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_ane, ane)
        print(f"embeds ANE sauvegardés : {args.save_ane}")

    n = min(t_tok_hf, ane.shape[1])
    a = ane[0, :n]  # [n, 3072]
    b = hf[0, :n]
    dot = (a * b).sum(-1)
    na = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    cos = dot / np.maximum(na, 1e-9)
    print(f"cosine par position (n={n}): min={cos.min():.4f} mean={cos.mean():.4f} max={cos.max():.4f}")
    print(f"cos[0:10]: {np.round(cos[:10], 4)}")
    print(f"cos[-10:]: {np.round(cos[-10:], 4)}")
    diff = np.abs(a - b)
    print(f"max abs diff: {diff.max():.4f} | mean abs diff: {diff.mean():.6f}")
    print(f"norme ANE[0]: {np.linalg.norm(a[0]):.2f} | norme HF[0]: {np.linalg.norm(b[0]):.2f}")
    bad = np.where(cos < 0.99)[0]
    print(f"positions avec cos < 0.99: {bad[:20]}{'...' if len(bad) > 20 else ''} (total {len(bad)})")

    # erreur relative globale, plus parlante que le cosinus seul
    rel = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-9)
    print(f"erreur relative L2 globale: {rel:.6f}")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({
            "mel_frames": int(t_proc),
            "hf_embeds_shape": list(hf.shape),
            "ane_embeds_shape": list(ane.shape),
            "n_compared": int(n),
            "cos_min": float(cos.min()),
            "cos_mean": float(cos.mean()),
            "cos_max": float(cos.max()),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "rel_l2": float(rel),
            "n_cos_below_0.99": int(len(bad)),
            "cos_per_position": [round(float(c), 6) for c in cos],
        }, indent=2))
        print(f"rapport : {args.report}")


if __name__ == "__main__":
    asyncio.run(main())
