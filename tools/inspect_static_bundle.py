#!/usr/bin/env python3
"""Inspecte le bundle static-shape iOS : fonctions (echelle), descripteurs."""
import asyncio
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

from coreai.runtime import AIModel, ComputeUnitKind, SpecializationOptions  # noqa: E402

# Racine du projet sur sys.path pour les imports qualifiés des paquets canoniques,
# que ce script soit lancé directement ou via un wrapper.
_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from tools.paths import PROJECT_ROOT  # noqa: E402

AIMODEL = PROJECT_ROOT / (
    "models/qwen3-0.6b-coreai-ios/ios/qwen3_0_6b_mixed_4bit_8bit_static.aimodel"
)


async def main() -> None:
    opts = SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine()
    )
    print("debut load...", flush=True)
    t0 = time.perf_counter()
    model = await AIModel.load(AIMODEL, specialization_options=opts)
    print(f"charge en {time.perf_counter() - t0:.1f}s", flush=True)
    names = model.function_names
    print(f"nb fonctions: {len(names)}", flush=True)
    print("fonctions:", names[:24], flush=True)
    for name in names[:2]:
        fn = model.load_function(name)
        d = fn.desc
        print(f"-- {name}:", flush=True)
        for n in d.input_names:
            desc = d.input_descriptor(n)
            print(f"   in  {n}: shape={desc.shape} dtype={desc.dtype}", flush=True)
        for n in d.output_names:
            desc = d.output_descriptor(n)
            print(f"   out {n}: shape={desc.shape} dtype={desc.dtype}", flush=True)
        for n in d.state_names:
            desc = d.state_descriptor(n)
            print(f"   state {n}: shape={desc.shape} dtype={desc.dtype}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
