#!/usr/bin/env python3
"""Debug : où apparaissent les hidden states nuls dans le forward eager ?"""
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
    audio = np.load(work_dir() / "audio_embeds_hf.npy")

    voxtral_cfg = json.loads((MODEL_DIR / "config.json").read_text())
    config = ex.build_config(voxtral_cfg, 26, CTX)
    model = ex.VoxtralTextForCausalLMForiOS(config, model_device="cpu")
    sd = ex.load_weights(MODEL_DIR / "model.safetensors", 26, torch.float16)
    model._mutate_state_dict(sd)
    model.load_state_dict(sd, strict=False)
    del sd
    gc.collect()
    model = model.to(torch.float16).eval()

    # stats du gather seul
    table = model.load_embeddings.embedding_table
    print(f"table: dtype={table.dtype} shape={tuple(table.shape)}")
    print(f"gather scale={model.gather_embeddings.scale.item()} "
          f"zero_point={model.gather_embeddings.zero_point.item()}")
    print(f"extend emb_scale={model.extend.emb_scale.item()} "
          f"zero_point={model.extend.emb_zero_point.item()}")
    ids_t = torch.tensor([ids], dtype=torch.int32)
    with torch.no_grad():
        g = model.gather_embeddings(ids_t, table)
    print(f"gather out: dtype={g.dtype} shape={tuple(g.shape)}")
    gn = g.reshape(n, -1).float().norm(dim=-1)
    print(f"gather norms[0:12]: {[round(float(x), 3) for x in gn[:12]]}")
    print(f"gather zero rows: {np.where(gn.numpy() == 0)[0].tolist()}")

    audio_t = torch.from_numpy(audio).to(torch.float16)

    def hook(module, args, output):
        q = output.shape[1]
        return output + audio_t[:, :q].unsqueeze(2)

    model.gather_embeddings.register_forward_hook(hook)

    # pre-hook sur extend pour voir l'input réel du transformeur
    def pre_hook(module, args):
        ti = args[0]
        tn = ti.reshape(ti.shape[0], ti.shape[1], -1).float().norm(dim=-1)[0]
        print(f"extend input norms[0:12]: {[round(float(x), 3) for x in tn[:12]]}")
        print(f"extend input zero rows: {np.where(tn.numpy() == 0)[0].tolist()}")

    model.extend.register_forward_pre_hook(pre_hook)

    input_ids = torch.tensor([ids], dtype=torch.int32)
    position_ids = torch.arange(n, dtype=torch.int32).to(torch.uint16).unsqueeze(0)
    in_step = torch.tensor([0], dtype=torch.int32)
    mask = ios_causal_mask(config.max_position_embeddings, n, 0, dtype=torch.float16)
    kv_shape = (config.num_hidden_layers, 1, config.num_key_value_heads * config.head_dim, 1, CTX)
    k_cache = torch.zeros(kv_shape, dtype=torch.float16)
    v_cache = torch.zeros(kv_shape, dtype=torch.float16)
    with torch.no_grad():
        logits = model(input_ids, position_ids, in_step, mask, k_cache, v_cache)
    lg = logits.detach().cpu().numpy().reshape(n, -1)
    zero_rows = np.where((lg == 0).all(-1))[0].tolist()
    print(f"logits zero rows: {zero_rows}")


if __name__ == "__main__":
    main()
