#!/usr/bin/env python3
"""Expérience différentielle : pourquoi le pipeline est-il 14× plus lent que le bench ?

Mesure, dans le même process :
  A. chunk0 extend_512_8 seul, offset 0 (style bench)
  B. chunk0 extend_512_8 seul, offset 40
  C. chaîne 4 chunks à offset 40 (q=8)
  D. lm_head q=8
  E. idem C+D avec toutes les conversions numpy du pipeline
 + vm_stat avant/après pour la pression mémoire.

Usage (depuis la racine du projet, avec le venv coreai) :
    python3 eval/bench_diff.py
"""
import asyncio
import os
import subprocess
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
ENCODER = str(exports_dir() / "encoder1600" / "encoder.aimodel")


def vm_stat(label):
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    fields = {}
    for line in out.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip().rstrip(".")
    page = 16384  # macOS arm64 page size
    free = int(fields.get("Pages free", 0)) * page / 1e9
    active = int(fields.get("Pages active", 0)) * page / 1e9
    compressed = int(fields.get("Pages occupied by compressor", 0)) * page / 1e9
    print(f"[vm_stat {label}] free={free:.1f} Go active={active:.1f} Go compressé={compressed:.1f} Go",
          flush=True)


async def time_it(label, coro_fn, n=5):
    await coro_fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(n):
        await coro_fn()
    dt = (time.perf_counter() - t0) / n
    print(f"{label}: {dt*1000:.1f} ms", flush=True)
    return dt


async def main() -> None:
    torch.set_default_dtype(torch.float16)
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    rng = np.random.default_rng(0)
    vm_stat("début")

    print("chargement des 4 chunks + lmhead + encodeur (comme le pipeline)...", flush=True)
    t0 = time.perf_counter()
    ais = [await AIModel.load(p, specialization_options=opts) for p in CHUNKS]
    lm_ai = await AIModel.load(LMHEAD, specialization_options=opts)
    enc_ai = await AIModel.load(ENCODER, specialization_options=opts)
    print(f"chargés en {time.perf_counter()-t0:.1f}s", flush=True)
    vm_stat("après chargement")

    table = (await ais[0].load_function("load_embeddings")(inputs={}, state={}))["embedding_table"]

    # états par chunk
    fns, states = [], []
    for ai in ais:
        fn = ai.load_function(f"extend_{CTX}_8")
        d = fn.desc
        fns.append(fn)
        states.append({n: NDArray.from_descriptor(d.state_descriptor(n)) for n in d.state_names})
    lm_fn = lm_ai.load_function("lm_head")

    def make_inputs(h, offset, q=8):
        pos = np.arange(offset, offset + q, dtype=np.uint16)[None, :]
        step = np.array([offset], dtype=np.int32)
        m = ios_causal_mask(CTX, q, offset, dtype=torch.float16).numpy().astype(np.float16)
        return {"transformer_input": NDArray(h), "position_ids": NDArray(pos),
                "in_step": NDArray(step), "causal_mask": NDArray(m),
                "embedding_table": table}

    h8 = rng.standard_normal((1, 8, 1, HIDDEN), dtype=np.float32).astype(np.float16)

    # A. chunk0 seul offset 0
    async def call_A():
        await fns[0](inputs=make_inputs(h8, 0), state=states[0])
    await time_it("A. chunk0 seul offset 0  ", call_A)

    # B. chunk0 seul offset 40
    async def call_B():
        await fns[0](inputs=make_inputs(h8, 40), state=states[0])
    await time_it("B. chunk0 seul offset 40 ", call_B)

    # C. chaîne 4 chunks offset 40
    async def call_C():
        h = h8
        for i in range(4):
            out = await fns[i](inputs=make_inputs(h, 40), state=states[i])
            h = out["out_hidden"].numpy()  # conversion comme le pipeline
        return h
    await time_it("C. chaîne 4 chunks offset 40 (avec .numpy() entre chunks)", call_C, n=3)

    # C2. chaîne sans .numpy() intermédiaire (garde NDArray)
    async def call_C2():
        h = NDArray(h8)
        for i in range(4):
            out = await fns[i](inputs={**make_inputs(h8, 40), "transformer_input": h},
                               state=states[i])
            h = out["out_hidden"]
        return h
    await time_it("C2. chaîne 4 chunks (NDArray natif entre chunks)", call_C2, n=3)

    # D. lm_head seul
    h_out = rng.standard_normal((1, 8, 1, HIDDEN), dtype=np.float32).astype(np.float16)

    async def call_D():
        await lm_fn(inputs={"hidden": NDArray(h_out)}, state={})
    await time_it("D. lm_head q=8 seul      ", call_D)

    # E. chaîne + lm_head + conversions complètes style pipeline
    async def call_E():
        h = h8
        for i in range(4):
            out = await fns[i](inputs=make_inputs(h, 40), state=states[i])
            h = out["out_hidden"].numpy()
        lout = await lm_fn(inputs={"hidden": NDArray(h)}, state={})
        logits = lout["logits"].numpy()[0, :, 0, :].astype(np.float32)
        return logits.argmax(-1)
    await time_it("E. chaîne+lm_head+convertions pipeline", call_E, n=3)

    vm_stat("fin")


if __name__ == "__main__":
    asyncio.run(main())
