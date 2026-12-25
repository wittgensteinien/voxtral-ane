#!/usr/bin/env python3
"""Smoke test de l'asset lm_head seul sur ANE : load + appel avec hidden aléatoire."""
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

ASSET = str(exports_dir() / "lmhead" / "lmhead.aimodel")


async def main() -> None:
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    print("load...", flush=True)
    ai = await AIModel.load(ASSET, specialization_options=opts)
    print("fonctions:", ai.function_names, flush=True)
    fn = ai.load_function("lm_head")
    d = fn.desc
    print("inputs:", d.input_names, "outputs:", d.output_names, flush=True)
    for n in d.input_names:
        desc = d.input_descriptor(n)
        print(f"  in {n}: shape={desc.shape} dtype={getattr(desc, 'dtype', '?')}", flush=True)

    rng = np.random.default_rng(0)
    hidden = rng.normal(0, 0.5, size=(1, 8, 1, 3072)).astype(np.float16)
    print("appel lm_head...", flush=True)
    out = await fn(inputs={"hidden": NDArray(hidden)}, state={})
    logits = out["logits"]
    print(f"logits: shape={logits.shape} strides={logits.strides}", flush=True)
    arr = logits.numpy().reshape(8, -1).astype(np.float32)
    print(f"finite: {np.isfinite(arr).all()}  sum={arr.sum():.2f}  "
          f"argmax par position: {arr.argmax(-1).tolist()}", flush=True)
    print("=> SMOKE OK", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
