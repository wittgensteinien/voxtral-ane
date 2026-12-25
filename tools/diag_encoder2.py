#!/usr/bin/env python3
"""Diag encodeur étage par étage : stem, couche 0, pile complète, projector —
HF vs module maison, pour localiser la divergence."""
import importlib
import sys
from pathlib import Path

import numpy as np
import torch

# Racine du projet sur sys.path pour les imports qualifiés des paquets canoniques,
# que ce script soit lancé directement ou via un wrapper.
_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

# Paquet canonique export/ importé via importlib ; référence HF via le paquet eval/.
ex = importlib.import_module("export.export_voxtral_encoder")  # noqa: E402
from eval.validate_voxtral_encoder import load_hf_reference  # noqa: E402

T_MEL = 800


def cmp(name, a, b):
    a = a.detach().cpu().numpy().astype(np.float32)
    b = b.detach().cpu().numpy().astype(np.float32)
    d = np.abs(a - b)
    an = a.reshape(-1, a.shape[-1]); bn = b.reshape(-1, b.shape[-1])
    cos = (an * bn).sum(-1) / (np.linalg.norm(an, axis=-1) * np.linalg.norm(bn, axis=-1) + 1e-9)
    print(f"{name}: max={d.max():.4f} mean={d.mean():.5f} cos_min={cos.min():.4f} cos_mean={cos.mean():.4f}", flush=True)


def main() -> None:
    torch.set_default_dtype(torch.float16)
    torch.manual_seed(42)
    model_dir = ex.MODEL_DIR
    audio_cfg, text_hidden = ex.build_encoder_config(model_dir)
    t_enc = T_MEL // 2
    inputs = ex.make_encoder_inputs(T_MEL, t_enc, audio_cfg["rope_parameters"]["rope_theta"],
                                    audio_cfg["head_dim"], audio_cfg["sliding_window"])
    rng = np.random.default_rng(42)
    mel = rng.uniform(-1.0, 1.5, size=(1, 128, T_MEL)).astype(np.float32)
    x_mel = torch.from_numpy(mel).to(torch.float16)

    enc, proj, cfg = load_hf_reference(model_dir, torch.float16)
    model = ex.VoxtralEncoderANE(audio_cfg, text_hidden, T_MEL)
    sd = ex.remap_encoder_state_dict(ex.load_encoder_weights(model_dir / "model.safetensors", torch.float16))
    model.load_state_dict(sd, strict=False)
    model = model.to(torch.float16).eval()

    mask = inputs["causal_mask"]
    rcos, rsin = inputs["rope_cos"], inputs["rope_sin"]

    with torch.no_grad():
        # --- stage 1 : stem ---
        hf_stem = enc.embedder(x_mel)  # [1, T_enc, 1280]
        x = x_mel.unsqueeze(2)
        x = torch.nn.functional.pad(x, (2, 0, 0, 0))
        x = ex.gelu_ane(model.conv1(x))
        x = torch.nn.functional.pad(x, (1, 0, 0, 0))
        x = ex.gelu_ane(model.conv2(x))
        my_stem = x.transpose(-3, -1).squeeze(2)  # [1, T_enc, 1280]
        cmp("stem HF vs maison", my_stem, hf_stem)

        # --- stage 2 : couche 0 (même input = stem HF) ---
        hf_in = hf_stem  # [1, T_enc, 1280]
        # HF layer 0 attend [B, T, C] + position_embeddings
        pos_ids = torch.arange(t_enc).unsqueeze(0)
        rot = enc.rotary_emb(hf_in, position_ids=pos_ids)
        hf_mask = torch.zeros(1, 1, t_enc, t_enc, dtype=torch.float16)
        k = torch.arange(t_enc).view(1, 1, 1, -1)
        q = torch.arange(t_enc).view(1, 1, -1, 1)
        hf_mask = hf_mask.masked_fill(k > q, -40000.0)  # causal (fenêtre 750 > T_enc)
        hf_l0 = enc.layers[0](hf_in, attention_mask=hf_mask, position_ids=pos_ids,
                              position_embeddings=rot)
        # maison layer 0 : input layout [1, T, 1, C]
        my_in = hf_stem.unsqueeze(2)  # [1, T_enc, 1, 1280]
        my_l0 = model.layers[0](my_in, rcos, rsin, mask)
        cmp("couche0 HF vs maison", my_l0.squeeze(2), hf_l0)

        # --- stage 3 : pile complète, erreur par couche ---
        hf_hidden = hf_in
        my_hidden = my_in
        for i, (hlayer, mlayer) in enumerate(zip(enc.layers, model.layers)):
            hf_hidden = hlayer(hf_hidden, attention_mask=hf_mask, position_ids=pos_ids,
                               position_embeddings=rot)
            my_hidden = mlayer(my_hidden, rcos, rsin, mask)
            if i % 4 == 3 or i < 3:
                a = my_hidden.squeeze(2).detach().cpu().numpy().astype(np.float32)
                b = hf_hidden.detach().cpu().numpy().astype(np.float32)
                d = np.abs(a - b)
                an = a.reshape(-1, a.shape[-1]); bn = b.reshape(-1, b.shape[-1])
                cos = (an * bn).sum(-1) / (np.linalg.norm(an, axis=-1) * np.linalg.norm(bn, axis=-1) + 1e-9)
                print(f"  après couche {i}: max={d.max():.4f} mean={d.mean():.5f} "
                      f"cos_min={cos.min():.4f} cos_mean={cos.mean():.4f} "
                      f"|hf|max={np.abs(b).max():.2f}", flush=True)
        hf_hidden = enc.norm(hf_hidden)
        my_hidden = model.norm(my_hidden)
        cmp("pile32+norm HF vs maison", my_hidden.squeeze(2), hf_hidden)

        # --- stage 4 : projector (même input = hidden HF) ---
        hf_proj_in = hf_hidden.reshape(1, -1, 1280 * 4)
        hf_out = proj(hf_proj_in)
        my_proj_in = hf_hidden.unsqueeze(2)  # [1, T, 1, C]
        x = my_proj_in.squeeze(2)
        x = x.reshape(1, x.shape[1] // 4, x.shape[-1] * 4)
        x = x.transpose(1, 2).unsqueeze(2)
        x = ex.gelu_ane(model.linear_1(x))
        x = model.linear_2(x)
        my_out = x.transpose(-3, -1).squeeze(2)
        cmp("projector HF vs maison", my_out, hf_out)


if __name__ == "__main__":
    main()
