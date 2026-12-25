#!/usr/bin/env python3
"""Validation EAGER de la classe d'export corrigée contre les vrais logits HF.

Teacher-forced : 108 tokens (prompt + générés HF) + audio_embeds HF injectés après
le gather d'embeddings. Compare les logits eager aux logits HF de référence
(work_dir()/hf_teacher_logits.npy, produits par eval/hf_teacher_logits.py).

Usage : python tools/eager_teacher.py  (avec le python du venv coreai)
"""
import gc
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Racine du projet sur sys.path pour les imports qualifiés des paquets canoniques,
# que ce script soit lancé directement ou via un wrapper.
_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

# Paquet canonique export/ importé via importlib.
ex = importlib.import_module("export.export_voxtral_decoder")  # noqa: E402

from coreai_models.primitives.ios.cache import causal_mask as ios_causal_mask  # noqa: E402
from tools.paths import DEFAULT_MODEL_DIR, work_dir  # noqa: E402

MODEL_DIR = DEFAULT_MODEL_DIR
CTX = 512


def main() -> None:
    torch.set_default_dtype(torch.float16)
    ids = json.loads((work_dir() / "hf_generated_ids.json").read_text())
    n = len(ids)
    audio = np.load(work_dir() / "audio_embeds_hf.npy")  # [1, 108, 3072]
    hf_logits = np.load(work_dir() / "hf_teacher_logits.npy")  # [108, vocab]
    print(f"tokens: {n} | audio_embeds: {audio.shape}", flush=True)

    voxtral_cfg = json.loads((MODEL_DIR / "config.json").read_text())
    config = ex.build_config(voxtral_cfg, 26, CTX)
    model = ex.VoxtralTextForCausalLMForiOS(config, model_device="cpu")
    sd = ex.load_weights(MODEL_DIR / "model.safetensors", 26, torch.float16)
    model._mutate_state_dict(sd)
    model.load_state_dict(sd, strict=False)
    del sd
    gc.collect()
    model = model.to(torch.float16).eval()
    print("modèle eager chargé (26 couches, classe corrigée)", flush=True)

    # injection des audio embeds après le gather (toutes les positions d'un coup)
    audio_t = torch.from_numpy(audio).to(torch.float16)  # [1, 108, 3072]

    def hook(module, args, output):
        # output: gathered [1, q, 1, 3072] -> ajoute audio_embeds[0:q]
        q = output.shape[1]
        return output + audio_t[:, :q].unsqueeze(2)

    model.gather_embeddings.register_forward_hook(hook)

    input_ids = torch.tensor([ids], dtype=torch.int32)
    position_ids = torch.arange(n, dtype=torch.int32).to(torch.uint16).unsqueeze(0)
    in_step = torch.tensor([0], dtype=torch.int32)
    mask = ios_causal_mask(config.max_position_embeddings, n, 0, dtype=torch.float16)
    kv_shape = (config.num_hidden_layers, 1, config.num_key_value_heads * config.head_dim, 1, CTX)
    k_cache = torch.zeros(kv_shape, dtype=torch.float16)
    v_cache = torch.zeros(kv_shape, dtype=torch.float16)

    with torch.no_grad():
        logits = model(input_ids, position_ids, in_step, mask, k_cache, v_cache)
    print(f"logits eager: {tuple(logits.shape)}", flush=True)
    eager = logits.detach().cpu().numpy().reshape(n, -1).astype(np.float32)
    np.save(work_dir() / "eager_teacher_logits.npy", eager)

    # ---------- comparaison vs HF ----------
    am_e = eager.argmax(-1)
    am_h = hf_logits.argmax(-1)
    agree = (am_e == am_h).mean()
    print(f"argmax agreement: {agree:.4f} ({int((am_e == am_h).sum())}/{n})")
    dot = (eager * hf_logits).sum(-1)
    nm = np.linalg.norm(eager, axis=-1) * np.linalg.norm(hf_logits, axis=-1)
    cos = dot / np.maximum(nm, 1e-9)
    print(f"cos logits: min={cos.min():.4f} mean={cos.mean():.4f}")
    disag = np.where(am_e != am_h)[0]
    print(f"positions en désaccord: {disag[:20]}{'...' if len(disag) > 20 else ''}")
    for p in (38, 47, 48, 49, 50, 57):
        te = np.argsort(eager[p])[-4:][::-1]
        th = np.argsort(hf_logits[p])[-4:][::-1]
        print(f"pos {p}: eager top4={[(int(t), round(float(eager[p][t]), 2)) for t in te]}")
        print(f"        HF    top4={[(int(t), round(float(hf_logits[p][t]), 2)) for t in th]}")


if __name__ == "__main__":
    main()
