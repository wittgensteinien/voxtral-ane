#!/usr/bin/env python3
"""Dump des descripteurs (inputs/states/outputs) de prompt_opt vs extend sur un asset."""
import asyncio
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

from coreai.runtime import AIModel, ComputeUnitKind, SpecializationOptions

# Racine du projet sur sys.path pour les imports qualifiés des paquets canoniques,
# que ce script soit lancé directement ou via un wrapper.
_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from tools.paths import exports_dir  # noqa: E402

ASSET = os.environ.get("DIAG_ASSET", str(exports_dir() / "full256h" / "decoder.aimodel"))


async def main() -> None:
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    ai = await AIModel.load(ASSET, specialization_options=opts)
    for name in ("prompt_opt_256_8", "extend_256_8"):
        if name not in ai.function_names:
            print(f"{name}: ABSENT", flush=True)
            continue
        fn = ai.load_function(name)
        d = fn.desc
        print(f"\n=== {name} ===", flush=True)
        for n in d.input_names:
            desc = d.input_descriptor(n)
            print(f"  in     {n}: shape={desc.shape} dtype={getattr(desc, 'dtype', '?')}", flush=True)
        for n in d.state_names:
            desc = d.state_descriptor(n)
            print(f"  state  {n}: shape={desc.shape} dtype={getattr(desc, 'dtype', '?')}", flush=True)
        for n in d.output_names:
            desc = d.output_descriptor(n)
            attrs = {a: getattr(desc, a) for a in dir(desc) if not a.startswith("_") and a not in ("shape", "dtype")}
            print(f"  output {n}: shape={desc.shape} dtype={getattr(desc, 'dtype', '?')} {attrs}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
