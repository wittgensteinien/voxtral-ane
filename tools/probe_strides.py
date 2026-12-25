#!/usr/bin/env python3
"""Sonde les strides (métadonnées) des tenseurs runtime de l'asset Voxtral exporté.
Ne lit PAS les valeurs (les vues interleavées ANE crashent numpy/torch via DLPack)."""
import asyncio
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

import numpy as np
from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions

# Racine du projet sur sys.path pour les imports qualifiés des paquets canoniques,
# que ce script soit lancé directement ou via un wrapper.
_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from tools.paths import exports_dir  # noqa: E402

ASSET = exports_dir() / "test" / "decoder.aimodel"


async def main() -> None:
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    ai = await AIModel.load(ASSET, specialization_options=opts)
    print("fonctions:", sorted(ai.function_names), flush=True)

    load_fn = ai.load_function("load_embeddings")
    out = await load_fn(inputs={}, state={})
    table = out["embedding_table"]
    print(f"embedding_table: shape={table.shape} strides={table.strides} dtype={table.dtype}", flush=True)

    # gather 8 tokens
    g = ai.load_function("gather_embeddings_8")
    ids = np.array([[1, 785, 6722, 315, 6323, 374, 100, 200]], dtype=np.int32)
    out = await g(inputs={"in_new_token_ids": NDArray(ids), "embedding_table": table}, state={})
    ti = out["gathered_embeddings"]
    print(f"gathered_embeddings: shape={ti.shape} strides={ti.strides} dtype={ti.dtype}", flush=True)

    # prefill rung
    fn = ai.load_function("prompt_opt_256_8")
    d = fn.desc
    state = {n: NDArray.from_descriptor(d.state_descriptor(n)) for n in d.state_names}
    for n, s in state.items():
        print(f"state {n}: shape={s.shape} strides={s.strides}", flush=True)
    import torch
    from coreai_models.primitives.ios.cache import causal_mask as ios_causal_mask
    pos = torch.arange(8, dtype=torch.int32).to(torch.uint16).unsqueeze(0)
    step = torch.tensor([0], dtype=torch.int32)
    m = ios_causal_mask(256, 8, 0, dtype=torch.float16)
    out = await fn(
        inputs={
            "transformer_input": ti,
            "position_ids": NDArray(pos.numpy()),
            "in_step": NDArray(step.numpy()),
            "causal_mask": NDArray(m.numpy().astype(np.float16)),
            "embedding_table": table,
        },
        state=state,
    )
    print("prefill OK, sorties:", {k: (v.shape, v.strides) for k, v in out.items()}, flush=True)

    # extend rung — strides des logits
    fn2 = ai.load_function("extend_256_8")
    d2 = fn2.desc
    pos2 = torch.arange(8, 16, dtype=torch.int32).to(torch.uint16).unsqueeze(0)
    step2 = torch.tensor([8], dtype=torch.int32)
    m2 = ios_causal_mask(256, 8, 8, dtype=torch.float16)
    ids2 = np.array([[45, 678, 912, 34, 5678, 90, 123, 456]], dtype=np.int32)
    out2g = await g(inputs={"in_new_token_ids": NDArray(ids2), "embedding_table": table}, state={})
    out2 = await fn2(
        inputs={
            "transformer_input": out2g["gathered_embeddings"],
            "position_ids": NDArray(pos2.numpy()),
            "in_step": NDArray(step2.numpy()),
            "causal_mask": NDArray(m2.numpy().astype(np.float16)),
            "embedding_table": table,
        },
        state=state,
    )
    for k, v in out2.items():
        print(f"extend sortie {k}: shape={v.shape} strides={v.strides} dtype={v.dtype}", flush=True)
    print("SONDE TERMINEE SANS CRASH", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
