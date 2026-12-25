#!/usr/bin/env python3
"""Exporte l'encodeur audio Voxtral Mini 4B Realtime (conv stem causal + 32 couches
Whisper-style + projector) en asset Core AI **fully-static** pour l'ANE.

Une seule fonction `encode` :
  inputs : input_features [1, 128, T_mel] fp16 (log-mel 100 Hz)
           causal_mask   [1, T_enc, 1, T_enc] fp16 additif (k<=q et k>=q-750 -> 0, sinon -40000)
           rope_cos/sin  [1, T_enc, 64] fp16 (tables RoPE theta=1e6, layout doublé)
  output : audio_embeds  [1, T_tok, 3072] fp16  (T_tok = T_mel / 8, 12,5 embeds/s)

Réutilise les primitives iOS d'Apple (Attention Conv2d 1x1 + SDPA par tête, RMSNorm,
apply_rope) — le pattern prouvé ANE du décodeur — avec les différences Whisper-style
de l'encodeur Voxtral : biais sur q/v/o_proj et down_proj, pas de GQA (32/32),
head_dim 64, GELU approché par sigmoïde (x*sigmoid(1.702x)) sur le stem et le projector,
RMSNorm en fp16 (pas d'upcast fp32, l'ANE ne le fait pas).

Usage (depuis la racine du projet, avec le python du venv d'export) :
    python export/export_voxtral_encoder.py \
        --t-mel 2400 --out <répertoire-de-sortie>
"""
import argparse
import asyncio
import json
import math
import sys
from pathlib import Path

# Racine du projet sur sys.path pour les imports qualifiés (tools.paths, ...),
# que ce script soit lancé directement ou via un wrapper.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import MistralConfig

from coreai_torch import TorchConverter, get_decomp_table
from coreai_models.models.ios.mistral import Attention as IOSAttention
# MaxAbsRMSNorm : overflow-safe en fp16 (le flux résiduel de l'encodeur Voxtral
# atteint |x|≈500 en couche 31 -> x² déborde le fp16 dans une RMSNorm classique).
# floor="add" : forme acceptée par le compilateur ANE (clamp/reciprocal d'amax rejetés).
from coreai_models.primitives.ios.rms_norm import MaxAbsRMSNorm
from coreai_models.primitives.ios.rope import rope_cos_sin, rope_inv_freq
from coreai_models.primitives.ios.sdpa import SDPA

from tools.paths import DEFAULT_MODEL_DIR

MODEL_DIR = DEFAULT_MODEL_DIR  # défaut canonique (tools/paths.py), surchargeable via --model-dir
NEG_INF_FP16 = -40000.0


def gelu_ane(x: torch.Tensor) -> torch.Tensor:
    """GELU approché ANE-friendly : x * sigmoid(1.702 x)."""
    return x * torch.sigmoid(1.702 * x)


class EncAttention(IOSAttention):
    """Attention iOS Apple + biais Whisper-style (q/v/o avec biais, k sans)."""

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        dim = config.hidden_size
        n_heads, n_kv, hd = self.n_heads, self.n_kv_heads, self.head_dim
        self.q_proj = nn.Conv2d(dim, n_heads * hd, kernel_size=1, bias=True)
        self.k_proj = nn.Conv2d(dim, n_kv * hd, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(dim, n_kv * hd, kernel_size=1, bias=True)
        self.o_proj = nn.Conv2d(n_heads * hd, dim, kernel_size=1, bias=True)


class EncMLP(nn.Module):
    """MLP iOS (Conv2d 1x1, SiLU) avec biais sur down_proj uniquement."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False)
        self.up_proj = nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False)
        self.down_proj = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(-3, -1)  # (B, dim, 1, S)
        up = self.up_proj(x)
        gate = F.silu(self.gate_proj(x))
        return self.down_proj(up * gate).transpose(-3, -1)


class EncLayer(nn.Module):
    """Couche encodeur pre-norm Whisper-style : x + attn(norm(x)) ; x + mlp(norm(x))."""

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = EncAttention(config, layer_idx)
        self.self_attn_layer_norm = MaxAbsRMSNorm(config.hidden_size, eps=config.rms_norm_eps,
                                                  floor="add")
        self.final_layer_norm = MaxAbsRMSNorm(config.hidden_size, eps=config.rms_norm_eps,
                                              floor="add")
        self.mlp = EncMLP(config.hidden_size, config.intermediate_size)

    def forward(self, x, rope_cos, rope_sin, causal_mask):
        h = x + self.self_attn(
            self.self_attn_layer_norm(x), rope_cos, rope_sin, None, causal_mask, None
        )
        return h + self.mlp(self.final_layer_norm(h))


class VoxtralEncoderANE(nn.Module):
    """Encodeur audio Voxtral complet en une passe fully-static."""

    def __init__(self, audio_config: dict, text_hidden: int, t_mel: int, downsample: int = 4) -> None:
        super().__init__()
        assert t_mel % (2 * downsample) == 0, "T_mel doit être multiple de 8"
        self.t_mel = t_mel
        self.t_enc = t_mel // 2
        self.t_tok = t_mel // (2 * downsample)
        hidden = audio_config["hidden_size"]
        head_dim = audio_config["head_dim"]

        enc_cfg = MistralConfig(
            hidden_size=hidden,
            intermediate_size=audio_config["intermediate_size"],
            num_hidden_layers=audio_config["num_hidden_layers"],
            num_attention_heads=audio_config["num_attention_heads"],
            num_key_value_heads=audio_config["num_key_value_heads"],
            head_dim=head_dim,
            rms_norm_eps=audio_config["rms_norm_eps"],
            max_position_embeddings=self.t_enc,
        )

        # Conv stem causal (left_pad = kernel - stride, comme VoxtralRealtimeCausalConv1d)
        self.conv1 = nn.Conv2d(audio_config["num_mel_bins"], hidden, kernel_size=(1, 3), bias=True)
        self.conv2 = nn.Conv2d(hidden, hidden, kernel_size=(1, 3), stride=(1, 2), bias=True)

        self.layers = nn.ModuleList(
            [EncLayer(enc_cfg, i) for i in range(audio_config["num_hidden_layers"])]
        )
        self.norm = MaxAbsRMSNorm(hidden, eps=audio_config["rms_norm_eps"], floor="add")

        # Projector : regroupement de 4 frames sur l'axe canal puis 2 Conv2d 1x1 + GELU approx
        self.downsample = downsample
        self.linear_1 = nn.Conv2d(hidden * downsample, text_hidden, kernel_size=1, bias=False)
        self.linear_2 = nn.Conv2d(text_hidden, text_hidden, kernel_size=1, bias=False)

    def forward(self, input_features, causal_mask, rope_cos, rope_sin):
        # input_features : [1, 128, T_mel]
        x = input_features.unsqueeze(2)                    # [1, 128, 1, T_mel]
        x = F.pad(x, (2, 0, 0, 0))                         # conv1 : left_pad = 3-1 = 2
        x = gelu_ane(self.conv1(x))                        # [1, 1280, 1, T_mel]
        x = F.pad(x, (1, 0, 0, 0))                         # conv2 : left_pad = 3-2 = 1
        x = gelu_ane(self.conv2(x))                        # [1, 1280, 1, T_enc]
        x = x.transpose(-3, -1)                            # [1, T_enc, 1, 1280]

        for layer in self.layers:
            x = layer(x, rope_cos, rope_sin, causal_mask)
        x = self.norm(x)                                   # [1, T_enc, 1, 1280]

        # Projector : [1, T_enc, 1280] -> [1, T_tok, 1280*4] (regroupe 4 frames, comme HF)
        x = x.squeeze(2)                                   # [1, T_enc, 1280]
        x = x.reshape(1, self.t_tok, x.shape[-1] * self.downsample)
        x = x.transpose(1, 2).unsqueeze(2)                 # [1, 5120, 1, T_tok]
        x = gelu_ane(self.linear_1(x))                     # [1, 3072, 1, T_tok]
        x = self.linear_2(x)                               # [1, 3072, 1, T_tok]
        return x.transpose(-3, -1).squeeze(2)              # [1, T_tok, 3072]


def build_encoder_config(model_dir: Path) -> tuple[dict, int]:
    cfg = json.loads((model_dir / "config.json").read_text())
    return cfg["audio_config"], cfg["text_config"]["hidden_size"]


def load_encoder_weights(path: Path, dtype: torch.dtype) -> dict:
    """Charge les tenseurs audio_tower.* et multi_modal_projector.* en dtype cible."""
    sd = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("audio_tower.") or k.startswith("multi_modal_projector."):
                sd[k] = f.get_tensor(k).to(dtype)
    return sd


def remap_encoder_state_dict(sd: dict) -> dict:
    """Remappe les noms HF vers les modules de VoxtralEncoderANE + reshape convs."""
    out = {}
    for k, v in sd.items():
        nk = k
        if k.startswith("audio_tower.embedder.conv1."):
            nk = k.replace("audio_tower.embedder.conv1.", "conv1.")
            if nk.endswith("weight"):
                v = v.unsqueeze(2)  # [out, in, 3] -> [out, in, 1, 3] pour Conv2d
        elif k.startswith("audio_tower.embedder.conv2."):
            nk = k.replace("audio_tower.embedder.conv2.", "conv2.")
            if nk.endswith("weight"):
                v = v.unsqueeze(2)
        elif k.startswith("audio_tower.layers."):
            nk = k.replace("audio_tower.layers.", "layers.")
        elif k == "audio_tower.norm.weight":
            nk = "norm.weight"
        elif k.startswith("multi_modal_projector.linear_1."):
            nk = k.replace("multi_modal_projector.linear_1.", "linear_1.")
            if nk.endswith("weight"):
                # HF Linear [out, in] -> Conv2d 1x1 [out, in, 1, 1]
                v = v.reshape(v.shape[0], v.shape[1], 1, 1)
        elif k.startswith("multi_modal_projector.linear_2."):
            nk = k.replace("multi_modal_projector.linear_2.", "linear_2.")
            if nk.endswith("weight"):
                v = v.reshape(v.shape[0], v.shape[1], 1, 1)
        else:
            continue
        # projections attention/MLP : Linear [out, in] -> Conv2d 1x1 [out, in, 1, 1]
        if nk.endswith("_proj.weight"):
            v = v.reshape(v.shape[0], v.shape[1], 1, 1)
        out[nk] = v
    return out


def make_encoder_inputs(t_mel: int, t_enc: int, rope_theta: float, head_dim: int, window: int,
                        dtype: torch.dtype = torch.float16) -> dict:
    """Inputs de référence : features nulles, masque causal+fenêtre, tables RoPE."""
    input_features = torch.zeros(1, 128, t_mel, dtype=dtype)
    # mask[k, q] = 0 si k <= q et k >= q - window, sinon -40000 ; shape [1, T_enc, 1, T_enc]
    k = torch.arange(t_enc).view(1, -1, 1, 1)
    q = torch.arange(t_enc).view(1, 1, 1, -1)
    mask = torch.zeros(1, t_enc, 1, t_enc, dtype=dtype)
    mask = mask.masked_fill((k > q) | (k < q - window), NEG_INF_FP16)
    positions = torch.arange(t_enc, dtype=torch.int32)
    inv_freq = rope_inv_freq(head_dim, rope_theta)
    rope_cos, rope_sin = rope_cos_sin(positions, inv_freq, dtype, full=True)
    rope_cos = rope_cos.unsqueeze(0)  # [1, T_enc, head_dim]
    rope_sin = rope_sin.unsqueeze(0)
    return {
        "input_features": input_features,
        "causal_mask": mask,
        "rope_cos": rope_cos,
        "rope_sin": rope_sin,
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-mel", type=int, default=2400, help="frames mel (multiple de 8) ; 2400 = 24 s")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = ap.parse_args()

    torch.set_default_dtype(torch.float16)

    audio_cfg, text_hidden = build_encoder_config(args.model_dir)
    rope_theta = audio_cfg["rope_parameters"]["rope_theta"]
    head_dim = audio_cfg["head_dim"]
    window = audio_cfg["sliding_window"]
    t_enc = args.t_mel // 2
    print(f"encodeur: layers={audio_cfg['num_hidden_layers']} hidden={audio_cfg['hidden_size']} "
          f"heads={audio_cfg['num_attention_heads']} head_dim={head_dim} "
          f"T_mel={args.t_mel} T_enc={t_enc} T_tok={args.t_mel // 8} window={window}", flush=True)

    model = VoxtralEncoderANE(audio_cfg, text_hidden, args.t_mel)
    sd = remap_encoder_state_dict(load_encoder_weights(args.model_dir / "model.safetensors", torch.float16))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"missing keys: {missing}", flush=True)
    print(f"unexpected keys: {unexpected}", flush=True)
    del sd
    model = model.to(torch.float16).eval()

    inputs = make_encoder_inputs(args.t_mel, t_enc, rope_theta, head_dim, window)
    print("tracing (fully static)...", flush=True)
    exported = torch.export.export(model, args=(), kwargs=inputs)
    exported = exported.run_decompositions(get_decomp_table())

    mode = TorchConverter.Mode.RELEASE
    converter = TorchConverter(mode=mode).add_exported_program(
        exported_program=exported,
        input_names=["input_features", "causal_mask", "rope_cos", "rope_sin"],
        output_names=["audio_embeds"],
        entrypoint_name="encode",
    )
    coreai_program = converter.to_coreai()
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / "encoder.aimodel"
    coreai_program.save_asset(out_file)
    print(f"saved: {out_file}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
