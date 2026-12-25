#!/usr/bin/env python3
"""Genere du texte avec un bundle .aimodel Core AI sur le Neural Engine (ou GPU/CPU).

Usage :
    env/bin/python scripts/run_aimodel_ane.py --backend ane --prompt "..." --tokens 24

Contrat d'entree (d'apres TokenInputHandler / CoreAISequentialEngine d'Apple,
repo apple/coreai-models) :
- input_ids   : [1, batch] int32 — uniquement les NOUVEAUX tokens
- position_ids: [1, processed + batch] int32 — valeurs 0..<total, sur TOUT
  l'axe des cles (prefix cache + nouveaux tokens), pas seulement les nouveaux
- state keyCache/valueCache : [layers, 1, kv_heads, capacite, head_dim] fp16,
  mis a jour IN-PLACE par le graphe a chaque passe (host-owned KV).
  La capacite doit etre >= processed + batch (le moteur Swift la fait
  croitre par 2x en partant de 256 ; ici on alloue assez grand d'avance).

Prérequis : macOS 27+ ; USE_OS_COREAI=1 est defini par ce script avant
import de coreai (sinon le runtime embarqué du wheel, sans delegates).
"""
import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("USE_OS_COREAI", "1")

from coreai.runtime import (  # noqa: E402
    AIModel,
    ComputeUnitKind,
    NDArray,
    SpecializationOptions,
)

# Racine du projet sur sys.path pour les imports qualifiés des paquets canoniques,
# que ce script soit lancé directement ou via un wrapper.
_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from tools.paths import PROJECT_ROOT  # noqa: E402

MODEL_DIR = PROJECT_ROOT / "models/qwen3-0.6b-coreai/macos"
AIMODEL = MODEL_DIR / "qwen3_0_6b_4bit_dynamic.aimodel"
MAX_CACHE = 512  # capacite KV allouee (>= prompt + generation)
# qwen3-0.6b : 28 couches, 8 tetes KV, head_dim 128 (descripteurs du bundle)
CACHE_SHAPE = (28, 1, 8, MAX_CACHE, 128)

KIND_MAP = {
    "ane": ComputeUnitKind.neural_engine(),
    "gpu": ComputeUnitKind.gpu(),
    "cpu": ComputeUnitKind.cpu(),
}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["ane", "gpu", "cpu"], default="ane")
    ap.add_argument("--prompt", default="What is the capital of Japan?")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--chat-template", action="store_true",
                    help="Applique le template de chat du tokenizer")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR / "tokenizer"))
    if args.chat_template and tok.chat_template is not None:
        ids_list = tok.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=True, add_generation_prompt=True,
        )
        if not isinstance(ids_list, list):
            ids_list = ids_list["input_ids"]
        if ids_list and isinstance(ids_list[0], list):
            ids_list = ids_list[0]
    else:
        ids_list = tok(args.prompt, return_tensors="np").input_ids[0].tolist()
    ids = np.array([ids_list], dtype=np.int32)
    seq = int(ids.shape[1])
    print(f"Prompt : {args.prompt!r} -> {seq} tokens")

    opts = SpecializationOptions.from_preferred_compute_unit_kind(KIND_MAP[args.backend])
    t0 = time.perf_counter()
    model = await AIModel.load(AIMODEL, specialization_options=opts)
    print(f"Modele charge en {time.perf_counter() - t0:.1f} s (prefere : {args.backend})")
    fn = model.load_function("main")

    state = {
        "keyCache": NDArray(np.zeros(CACHE_SHAPE, dtype=np.float16)),
        "valueCache": NDArray(np.zeros(CACHE_SHAPE, dtype=np.float16)),
    }

    async def forward(new_ids: np.ndarray, processed: int) -> np.ndarray:
        """Une passe : position_ids couvre tout l'axe des cles [0..<processed+len(new_ids)]."""
        batch = new_ids.shape[1]
        total = processed + batch
        pos = np.arange(total, dtype=np.int32)[None, :]
        out = await fn(
            inputs={"input_ids": NDArray(new_ids), "position_ids": NDArray(pos)},
            state=state,
        )
        return out["logits"].numpy()

    # --- prefill ---
    t0 = time.perf_counter()
    logits = await forward(ids, 0)
    prefill_s = time.perf_counter() - t0
    next_id = int(logits[0, -1].argmax())
    print(f"Prefill : {prefill_s * 1000:.0f} ms pour {seq} tokens")

    # --- decode glouton ---
    generated = [next_id]
    decode_times = []
    processed = seq
    for _ in range(args.tokens - 1):
        inp = np.array([[next_id]], dtype=np.int32)
        t0 = time.perf_counter()
        logits = await forward(inp, processed)
        decode_times.append(time.perf_counter() - t0)
        processed += 1
        next_id = int(logits[0, -1].argmax())
        generated.append(next_id)
        if tok.eos_token_id is not None and next_id == tok.eos_token_id:
            break

    text = tok.decode(generated)
    dt = np.asarray(decode_times)
    med = float(np.median(dt)) if dt.size else float("nan")
    print(f"\nTexte genere : {text!r}")
    if dt.size:
        print(
            f"Decode : {dt.size} tokens, mediane {med * 1000:.0f} ms/token "
            f"-> {1.0 / med:.1f} tok/s"
        )


if __name__ == "__main__":
    asyncio.run(main())
