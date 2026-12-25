#!/usr/bin/env python3
"""Inspecte un bundle .aimodel Core AI et verifie la specialisation Neural Engine.

Usage :
    env/bin/python scripts/inspect_aimodel.py [chemin.aimodel]

Prérequis : macOS 27+ (framework Core AI de l'OS). Ce script definit
USE_OS_COREAI=1 avant l'import de coreai : sans cela, le runtime embarqué
dans le wheel est utilise et ne supporte pas les delegates (donc pas de
choix du compute unit).
"""
import asyncio
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

from coreai.runtime import (  # noqa: E402
    AIModel,
    ComputeUnitKind,
    SpecializationOptions,
)

# Racine du projet sur sys.path pour les imports qualifiés des paquets canoniques,
# que ce script soit lancé directement ou via un wrapper.
_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from tools.paths import PROJECT_ROOT  # noqa: E402

DEFAULT_MODEL = PROJECT_ROOT / (
    "models/qwen3-0.6b-coreai/macos/qwen3_0_6b_4bit_dynamic.aimodel"
)


async def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MODEL

    kinds = [str(k) for k in ComputeUnitKind.available_kinds()]
    print(f"Compute units disponibles : {kinds}")
    print(
        "Specialisation supportee (OS Core AI) : "
        f"{SpecializationOptions.is_supported()}"
    )

    opts = SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine()
    )
    print(
        f"Prefere : {opts.preferred_compute_unit_kind} | "
        f"Autorises : {[str(k) for k in opts.allowed_compute_unit_kinds]}"
    )

    print(f"\nChargement de {path} ...")
    print("(1er load : compilation on-device ~30-60 s ; ensuite cache)")
    model = await AIModel.load(path, specialization_options=opts)
    print("Modele charge.")

    for name in model.function_names:
        fn = model.load_function(name)
        d = fn.desc
        print(f"\nFonction << {name} >> :")
        for label, names, desc_fn in (
            ("entree", d.input_names, d.input_descriptor),
            ("sortie", d.output_names, d.output_descriptor),
            ("etat", d.state_names, d.state_descriptor),
        ):
            for n in names:
                try:
                    desc = desc_fn(n)
                    print(f"  {label:6s} {n}: shape={desc.shape} dtype={desc.dtype}")
                except Exception as e:
                    print(f"  {label:6s} {n}: (descripteur indisponible: {e})")

    debug = model._debug_infos
    out = PROJECT_ROOT / "benchmarks" / f"{path.name}_debug_infos.json"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(debug)
    print(f"\nDebug infos ecrites dans {out} ({len(debug)} octets)")


if __name__ == "__main__":
    asyncio.run(main())
