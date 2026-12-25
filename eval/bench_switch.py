#!/usr/bin/env python3
"""Test de l'hypothèse 'coût de switch de programme' : alterner chunk0/chunk1 et
mesurer chaque appel. Si chaque switch coûte ~450 ms (ré-upload des poids), les appels
consécutifs sur le même chunk seront rapides et les alternés lents.

Usage (depuis la racine du projet, avec le venv coreai) :
    python3 eval/bench_switch.py
"""
import asyncio
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from tools.paths import work_dir  # noqa: E402

from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions  # noqa: E402
from coreai_models.primitives.ios.cache import causal_mask as ios_causal_mask  # noqa: E402

CTX = 512
HIDDEN = 3072
CHUNKS = [str(work_dir() / "voxtral-exports-v2" / f"chunk{i}" / "decoder.aimodel")
          for i in range(4)]


async def main() -> None:
    torch.set_default_dtype(torch.float16)
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    rng = np.random.default_rng(0)

    print("chargement chunk0 + chunk1...", flush=True)
    ai0 = await AIModel.load(CHUNKS[0], specialization_options=opts)
    ai1 = await AIModel.load(CHUNKS[1], specialization_options=opts)
    table = (await ai0.load_function("load_embeddings")(inputs={}, state={}))["embedding_table"]

    fns, states = [], []
    for ai in (ai0, ai1):
        fn = ai.load_function(f"extend_{CTX}_8")
        d = fn.desc
        fns.append(fn)
        states.append({n: NDArray.from_descriptor(d.state_descriptor(n)) for n in d.state_names})

    h8 = rng.standard_normal((1, 8, 1, HIDDEN), dtype=np.float32).astype(np.float16)
    pos = np.arange(8, dtype=np.uint16)[None, :]
    step = np.array([0], dtype=np.int32)
    m = ios_causal_mask(CTX, 8, 0, dtype=torch.float16).numpy().astype(np.float16)

    def inputs(h):
        return {"transformer_input": NDArray(h), "position_ids": NDArray(pos),
                "in_step": NDArray(step), "causal_mask": NDArray(m),
                "embedding_table": table}

    async def call(i, h):
        t0 = time.perf_counter()
        out = await fns[i](inputs=inputs(h), state=states[i])
        dt = time.perf_counter() - t0
        return out["out_hidden"].numpy(), dt

    # 1. chunk0 consecutive x5
    print("--- chunk0 x5 consécutifs ---", flush=True)
    h = h8
    for k in range(5):
        h, dt = await call(0, h)
        print(f"  appel {k}: {dt*1000:.1f} ms", flush=True)

    # 2. chunk1 consecutive x5
    print("--- chunk1 x5 consécutifs ---", flush=True)
    h = h8
    for k in range(5):
        h, dt = await call(1, h)
        print(f"  appel {k}: {dt*1000:.1f} ms", flush=True)

    # 3. alternance 0,1,0,1,0,1
    print("--- alternance 0,1,0,1,0,1 ---", flush=True)
    h = h8
    for k in range(6):
        i = k % 2
        h, dt = await call(i, h)
        print(f"  appel chunk{i}: {dt*1000:.1f} ms", flush=True)

    # 4. cycle 0,1,0,1 avec h frais (numpy) à chaque fois (pas de dépendance)
    print("--- alternance avec h frais (numpy random) ---", flush=True)
    for k in range(6):
        i = k % 2
        h_fresh = rng.standard_normal((1, 8, 1, HIDDEN), dtype=np.float32).astype(np.float16)
        _, dt = await call(i, h_fresh)
        print(f"  appel chunk{i}: {dt*1000:.1f} ms", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
