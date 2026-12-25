#!/usr/bin/env python3
"""Précise la nature du coût de switch :
  - gather_8 <-> extend_512_8 dans le MÊME asset (chunk0) : switch intra-asset ?
  - extend chunk0 <-> lm_head (autre asset, table 805 Mo vs poids 1,7 Go) : proportionnel ?
  - extend chunk0 <-> extend chunk3 (6 couches vs 7) : proportionnel à la taille ?

Usage (depuis la racine du projet, avec le venv coreai) :
    python3 eval/bench_switch2.py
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
from tools.paths import exports_dir, work_dir  # noqa: E402

from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions  # noqa: E402
from coreai_models.primitives.ios.cache import causal_mask as ios_causal_mask  # noqa: E402

CTX = 512
HIDDEN = 3072
CHUNKS = [str(work_dir() / "voxtral-exports-v2" / f"chunk{i}" / "decoder.aimodel")
          for i in range(4)]
LMHEAD = str(exports_dir() / "lmhead" / "lmhead.aimodel")


async def main() -> None:
    torch.set_default_dtype(torch.float16)
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    rng = np.random.default_rng(0)

    ai0 = await AIModel.load(CHUNKS[0], specialization_options=opts)
    ai3 = await AIModel.load(CHUNKS[3], specialization_options=opts)
    lm_ai = await AIModel.load(LMHEAD, specialization_options=opts)
    table = (await ai0.load_function("load_embeddings")(inputs={}, state={}))["embedding_table"]

    ext0 = ai0.load_function(f"extend_{CTX}_8")
    d0 = ext0.desc
    st0 = {n: NDArray.from_descriptor(d0.state_descriptor(n)) for n in d0.state_names}
    ext3 = ai3.load_function(f"extend_{CTX}_8")
    d3 = ext3.desc
    st3 = {n: NDArray.from_descriptor(d3.state_descriptor(n)) for n in d3.state_names}
    gather = ai0.load_function("gather_embeddings_8")
    lm_fn = lm_ai.load_function("lm_head")

    h8 = rng.standard_normal((1, 8, 1, HIDDEN), dtype=np.float32).astype(np.float16)
    pos = np.arange(8, dtype=np.uint16)[None, :]
    step = np.array([0], dtype=np.int32)
    m = ios_causal_mask(CTX, 8, 0, dtype=torch.float16).numpy().astype(np.float16)
    ids = np.zeros((1, 8), dtype=np.int32)

    def ext_inputs(h):
        return {"transformer_input": NDArray(h), "position_ids": NDArray(pos),
                "in_step": NDArray(step), "causal_mask": NDArray(m),
                "embedding_table": table}

    async def timed(label, coro):
        t0 = time.perf_counter()
        await coro()
        print(f"  {label}: {(time.perf_counter()-t0)*1000:.1f} ms", flush=True)

    async def do_ext0():
        await ext0(inputs=ext_inputs(h8), state=st0)

    async def do_ext3():
        await ext3(inputs=ext_inputs(h8), state=st3)

    async def do_gather():
        await gather(inputs={"in_new_token_ids": NDArray(ids), "embedding_table": table}, state={})

    async def do_lm():
        await lm_fn(inputs={"hidden": NDArray(h8)}, state={})

    print("--- warmup de chaque fonction ---", flush=True)
    await do_ext0(); await do_ext3(); await do_gather(); await do_lm()

    print("--- gather <-> extend0 (même asset chunk0) ---", flush=True)
    for k in range(4):
        await timed(f"gather     #{k}", do_gather)
        await timed(f"extend0    #{k}", do_ext0)

    print("--- extend0 <-> lm_head (assets différents) ---", flush=True)
    for k in range(4):
        await timed(f"extend0    #{k}", do_ext0)
        await timed(f"lm_head    #{k}", do_lm)

    print("--- extend0 <-> extend3 (7 vs 6 couches) ---", flush=True)
    for k in range(4):
        await timed(f"extend0    #{k}", do_ext0)
        await timed(f"extend3    #{k}", do_ext3)

    print("--- lm_head <-> gather (petits) ---", flush=True)
    for k in range(3):
        await timed(f"lm_head    #{k}", do_lm)
        await timed(f"gather     #{k}", do_gather)


if __name__ == "__main__":
    asyncio.run(main())
