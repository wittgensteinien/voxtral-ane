"""Diagnostic minimal : charge UN asset ANE et une fonction, puis quitte.

Usage : python scripts/ane_load_probe.py <aimodel> <fonction>
Aucun calcul, aucune allocation d'entrées : uniquement load + load_function.
"""
import asyncio
import sys
import time


async def main():
    path, fn = sys.argv[1], sys.argv[2]
    from coreai.runtime import AIModel, ComputeUnitKind, SpecializationOptions

    opts = SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine()
    )
    t0 = time.perf_counter()
    ai = await AIModel.load(path, specialization_options=opts)
    t1 = time.perf_counter()
    f = ai.load_function(fn)
    t2 = time.perf_counter()
    print(f"OK asset={path} fn={fn} load={t1-t0:.2f}s load_function={t2-t1:.2f}s")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:  # diagnostic : on veut le message exact
        print(f"ECHEC asset={sys.argv[1]} fn={sys.argv[2]} : {type(exc).__name__}: {exc}")
        sys.exit(1)
