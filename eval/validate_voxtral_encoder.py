#!/usr/bin/env python3
"""Valide l'asset encodeur audio Voxtral : sortie runtime Core AI vs référence HF eager.

1. Référence : VoxtralRealtimeEncoder + projector HF (transformers) sur un log-mel
   aléatoire, poids réels du checkpoint.
2. Runtime : fonction `encode` de l'asset exporté, mêmes inputs.
3. Compare les audio_embeds (erreur relative, cos similarity par token).

Usage (depuis la racine du projet, avec le venv coreai) :
    python3 eval/validate_voxtral_encoder.py \
        --asset "${VOXTRAL_EXPORTS_DIR}/encoder/encoder.aimodel" \
        --t-mel 2400 [--compute-unit gpu]
"""
import argparse
import asyncio
import gc
import importlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Module canonique de export/ chargé via importlib (paquet nommé « export »,
# mot réservé dans plusieurs langages : on évite toute ambiguïté syntaxique).
ex = importlib.import_module("export.export_voxtral_encoder")  # noqa: E402
from tools.paths import DEFAULT_MODEL_DIR  # noqa: E402

from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions  # noqa: E402


def load_hf_reference(model_dir: Path, dtype: torch.dtype):
    """Construit l'encodeur + projector HF et charge les poids du checkpoint."""
    from transformers.models.voxtral_realtime.configuration_voxtral_realtime import (
        VoxtralRealtimeConfig,
    )
    from transformers.models.voxtral_realtime.modeling_voxtral_realtime import (
        VoxtralRealtimeEncoder,
        VoxtralRealtimeMultiModalProjector,
    )

    cfg = VoxtralRealtimeConfig.from_pretrained(model_dir)
    enc = VoxtralRealtimeEncoder(cfg.audio_config)
    proj = VoxtralRealtimeMultiModalProjector(cfg)

    sd_enc, sd_proj = {}, {}
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("audio_tower."):
                sd_enc[k[len("audio_tower."):]] = f.get_tensor(k).to(dtype)
            elif k.startswith("multi_modal_projector."):
                sd_proj[k[len("multi_modal_projector."):]] = f.get_tensor(k).to(dtype)
    print(f"HF ref: missing enc={enc.load_state_dict(sd_enc, strict=False)[0]} "
          f"proj={proj.load_state_dict(sd_proj, strict=False)[0]}", flush=True)
    return enc.eval(), proj.eval(), cfg


@torch.no_grad()
def hf_reference_audio_embeds(enc, proj, input_features: torch.Tensor) -> torch.Tensor:
    """Chaîne HF exacte : embedder -> encodeur -> reshape -> projector."""
    emb = enc.embedder(input_features)                      # [1, T_enc, 1280]
    out = enc(inputs_embeds=emb)                            # 32 couches + norm
    hidden = out.last_hidden_state                          # [1, T_enc, 1280]
    hidden = hidden.reshape(hidden.shape[0], -1, hidden.shape[-1] * 4)
    return proj(hidden)                                     # [1, T_tok, 3072]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", type=Path, required=True)
    ap.add_argument("--t-mel", type=int, default=2400)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--compute-unit", type=str, default="gpu",
                    choices=["neural-engine", "gpu", "cpu"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.set_default_dtype(torch.float16)
    torch.manual_seed(args.seed)

    audio_cfg, text_hidden = ex.build_encoder_config(args.model_dir)
    t_enc = args.t_mel // 2
    rope_theta = audio_cfg["rope_parameters"]["rope_theta"]
    head_dim = audio_cfg["head_dim"]
    window = audio_cfg["sliding_window"]

    # inputs partagés (mêmes valeurs pour la référence et le runtime)
    inputs = ex.make_encoder_inputs(args.t_mel, t_enc, rope_theta, head_dim, window)
    rng = np.random.default_rng(args.seed)
    # log-mel réalistes : valeurs dans [-1, 1.5] environ
    mel = rng.uniform(-1.0, 1.5, size=(1, 128, args.t_mel)).astype(np.float32)
    inputs["input_features"] = torch.from_numpy(mel).to(torch.float16)

    # ---------- référence HF eager ----------
    enc, proj, cfg = load_hf_reference(args.model_dir, torch.float16)
    with torch.no_grad():
        ref = hf_reference_audio_embeds(enc, proj, inputs["input_features"])
    ref_np = ref.detach().cpu().numpy().astype(np.float32)
    print(f"ref audio_embeds: {ref_np.shape}", flush=True)
    del enc, proj
    gc.collect()

    # ---------- runtime Core AI ----------
    unit = {
        "neural-engine": ComputeUnitKind.neural_engine(),
        "gpu": ComputeUnitKind.gpu(),
        "cpu": ComputeUnitKind.cpu(),
    }[args.compute_unit]
    opts = SpecializationOptions.from_preferred_compute_unit_kind(unit)
    print(f"compute unit préférée: {args.compute_unit}", flush=True)
    ai = await AIModel.load(args.asset, specialization_options=opts)
    print(f"fonctions asset: {sorted(ai.function_names)}", flush=True)

    fn = ai.load_function("encode")
    d = fn.desc
    print(f"inputs: {d.input_names} outputs: {d.output_names}", flush=True)
    rt_out = await fn(
        inputs={
            "input_features": NDArray(inputs["input_features"].numpy()),
            "causal_mask": NDArray(inputs["causal_mask"].numpy()),
            "rope_cos": NDArray(inputs["rope_cos"].numpy()),
            "rope_sin": NDArray(inputs["rope_sin"].numpy()),
        },
        state={},
    )
    rt = rt_out["audio_embeds"]
    print(f"rt audio_embeds: shape={rt.shape} strides={rt.strides}", flush=True)
    rt_np = rt.numpy().reshape(ref_np.shape).astype(np.float32)

    # ---------- comparaison ----------
    diff = np.abs(ref_np - rt_np)
    rel = diff.max() / (np.abs(ref_np).max() + 1e-6)
    # cos similarity par token
    ref_n = ref_np.reshape(-1, ref_np.shape[-1])
    rt_n = rt_np.reshape(-1, rt_np.shape[-1])
    cos = (ref_n * rt_n).sum(-1) / (
        np.linalg.norm(ref_n, axis=-1) * np.linalg.norm(rt_n, axis=-1) + 1e-9
    )
    print(f"\nmax|diff|={diff.max():.5f}  mean|diff|={diff.mean():.6f}", flush=True)
    print(f"max|diff| / max|ref| = {rel:.4f}", flush=True)
    print(f"cos similarity par token: min={cos.min():.5f} mean={cos.mean():.5f}", flush=True)
    verdict = "OK" if rel < 0.05 and cos.min() > 0.999 else "ÉCART À INVESTIGUER"
    print(f"=> {verdict}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
