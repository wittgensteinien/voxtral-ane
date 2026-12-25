#!/usr/bin/env python3
"""Inspecte les assets chunks : fonctions, shapes d'état (nb couches, ctx)."""
import asyncio
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

from coreai.runtime import AIModel, ComputeUnitKind, SpecializationOptions  # noqa: E402

# Racine du projet sur sys.path pour les imports qualifiés des paquets canoniques,
# que ce script soit lancé directement ou via un wrapper.
_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from tools.paths import exports_dir  # noqa: E402


async def main() -> None:
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    for name in ("chunk0", "chunk1", "chunk2", "chunk3", "lmhead", "encoder1600"):
        path = exports_dir() / name / (
            "lmhead.aimodel" if name == "lmhead" else
            "encoder.aimodel" if name == "encoder1600" else "decoder.aimodel"
        )
        ai = await AIModel.load(path, specialization_options=opts)
        print(f"=== {name}: fonctions={ai.function_names}")
        for fn_name in ai.function_names:
            fn = ai.load_function(fn_name)
            d = fn.desc
            states = []
            for sn in d.state_names:
                sd = d.state_descriptor(sn)
                states.append(f"{sn}{tuple(sd.shape)}")
            print(f"  {fn_name}: states={states}")


if __name__ == "__main__":
    asyncio.run(main())
