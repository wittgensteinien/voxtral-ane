#!/usr/bin/env python3
"""Diagnostique l'écart encodeur : (a) module eager maison vs HF, (b) ANE vs module eager.
Profil d'erreur par position pour localiser (stem conv ? couches ? projector ?)."""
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

# Paquet canonique export/ importé via importlib ; référence HF via le paquet eval/.
ex = importlib.import_module("export.export_voxtral_encoder")  # noqa: E402
from eval.validate_voxtral_encoder import load_hf_reference, hf_reference_audio_embeds  # noqa: E402
from tools.paths import exports_dir  # noqa: E402

T_MEL = 800
ENCODER_ASSET = exports_dir() / "encoder_test" / "encoder.aimodel"


async def main() -> None:
    torch.set_default_dtype(torch.float16)
    torch.manual_seed(42)
    model_dir = ex.MODEL_DIR
    audio_cfg, text_hidden = ex.build_encoder_config(model_dir)
    t_enc = T_MEL // 2

    inputs = ex.make_encoder_inputs(T_MEL, t_enc, audio_cfg["rope_parameters"]["rope_theta"],
                                    audio_cfg["head_dim"], audio_cfg["sliding_window"])
    rng = np.random.default_rng(42)
    mel = rng.uniform(-1.0, 1.5, size=(1, 128, T_MEL)).astype(np.float32)
    inputs["input_features"] = torch.from_numpy(mel).to(torch.float16)

    # (a) référence HF
    enc, proj, cfg = load_hf_reference(model_dir, torch.float16)
    with torch.no_grad():
        ref = hf_reference_audio_embeds(enc, proj, inputs["input_features"])
    ref_np = ref.detach().cpu().numpy().astype(np.float32)
    del enc, proj

    # (b) module eager maison (mêmes poids)
    model = ex.VoxtralEncoderANE(audio_cfg, text_hidden, T_MEL)
    sd = ex.remap_encoder_state_dict(ex.load_encoder_weights(model_dir / "model.safetensors", torch.float16))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"eager maison: missing={missing} unexpected={unexpected}", flush=True)
    model = model.to(torch.float16).eval()
    with torch.no_grad():
        mine = model(inputs["input_features"], inputs["causal_mask"], inputs["rope_cos"], inputs["rope_sin"])
    mine_np = mine.detach().cpu().numpy().astype(np.float32)
    del model, sd

    def report(name, a, b):
        d = np.abs(a - b)
        rel = d.max() / (np.abs(b).max() + 1e-6)
        an = a.reshape(-1, a.shape[-1])
        bn = b.reshape(-1, b.shape[-1])
        cos = (an * bn).sum(-1) / (np.linalg.norm(an, axis=-1) * np.linalg.norm(bn, axis=-1) + 1e-9)
        print(f"{name}: max|diff|={d.max():.4f} mean={d.mean():.5f} rel={rel:.4f} "
              f"cos min={cos.min():.4f} mean={cos.mean():.4f}", flush=True)
        # profil par position (toutes les 10 positions)
        per_pos = d.reshape(-1, d.shape[-1]).max(-1)
        idx = np.argsort(per_pos)[-5:][::-1]
        print(f"  pires positions: {idx.tolist()} errs={per_pos[idx].round(3).tolist()}", flush=True)
        print(f"  profil (toutes les 10 pos): {per_pos[::10].round(3).tolist()}", flush=True)

    print("\n--- (a) eager maison vs HF ---", flush=True)
    report("maison_vs_HF", mine_np, ref_np)

    # (c) ANE vs eager maison
    from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    ai = await AIModel.load(ENCODER_ASSET, specialization_options=opts)
    fn = ai.load_function("encode")
    out = await fn(inputs={k: NDArray(v.numpy()) for k, v in inputs.items()}, state={})
    rt = out["audio_embeds"].numpy().reshape(mine_np.shape).astype(np.float32)
    print("\n--- (b) ANE vs eager maison ---", flush=True)
    report("ANE_vs_maison", rt, mine_np)
    print("\n--- (c) ANE vs HF ---", flush=True)
    report("ANE_vs_HF", rt, ref_np)


if __name__ == "__main__":
    asyncio.run(main())
