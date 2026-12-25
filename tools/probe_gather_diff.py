#!/usr/bin/env python3
"""Sonde : où la divergence entre-l'adresse entre l'asset OK (ladder défaut) et l'asset
cassé (ladder réduit) ? Compare les valeurs de sortie de load_embeddings/gather_8
et les descripteurs des rungs entre les deux assets.

Usage : python tools/probe_gather_diff.py  (avec le python du venv coreai)
"""
import asyncio
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_OS_COREAI", "1")

import numpy as np  # noqa: E402
from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions  # noqa: E402

# Racine du projet sur sys.path pour les imports qualifiés des paquets canoniques,
# que ce script soit lancé directement ou via un wrapper.
_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from tools.paths import exports_dir  # noqa: E402

# Artefacts historiques : sous exports_dir() (VOXTRAL_EXPORTS_DIR, sinon
# <work_dir>/voxtral-exports — emplacement historique conservé par défaut).
ASSETS = {
    "OLD_ok": exports_dir() / "test" / "decoder.aimodel",
    "NEW_bad": exports_dir() / "test1b" / "decoder.aimodel",
}
TOKENS = [1, 785, 6722, 315, 6323, 374, 100, 200]


async def probe(name: str, path: Path) -> dict:
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    ai = await AIModel.load(path, specialization_options=opts)
    print(f"\n=== {name} : {len(ai.function_names)} fonctions ===", flush=True)
    print("fonctions:", sorted(ai.function_names), flush=True)

    # descripteurs des rungs communs
    for fn_name in ("gather_embeddings_8", "extend_256_8", "prompt_opt_256_8"):
        if fn_name not in ai.function_names:
            print(f"  {fn_name}: ABSENT", flush=True)
            continue
        fn = ai.load_function(fn_name)
        d = fn.desc
        print(f"  {fn_name}:", flush=True)
        for n in d.input_names:
            desc = d.input_descriptor(n)
            print(f"    in  {n}: shape={desc.shape} dtype={getattr(desc, 'dtype', '?')} "
                  f"strides={getattr(desc, 'strides', 'n/a')}", flush=True)
        for n in d.state_names:
            desc = d.state_descriptor(n)
            print(f"    state {n}: shape={desc.shape} dtype={getattr(desc, 'dtype', '?')} "
                  f"strides={getattr(desc, 'strides', 'n/a')}", flush=True)
        for n in d.output_names:
            desc = d.output_descriptor(n)
            print(f"    out {n}: shape={desc.shape} dtype={getattr(desc, 'dtype', '?')} "
                  f"strides={getattr(desc, 'strides', 'n/a')}", flush=True)

    # valeurs : load_embeddings -> table, gather_8 -> gathered
    load_fn = ai.load_function("load_embeddings")
    table = (await load_fn(inputs={}, state={}))["embedding_table"]
    print(f"  table: shape={table.shape} strides={table.strides}", flush=True)

    g = ai.load_function("gather_embeddings_8")
    out = await g(
        inputs={
            "in_new_token_ids": NDArray(np.array([TOKENS], dtype=np.int32)),
            "embedding_table": table,
        },
        state={},
    )
    gathered = out["gathered_embeddings"]
    arr = gathered.numpy()  # contigu d'après les findings
    print(f"  gathered: shape={gathered.shape} strides={gathered.strides}", flush=True)
    print(f"  gathered sum={arr.sum():.6f} mean={arr.mean():.6f} "
          f"first8={arr.reshape(-1)[:8].tolist()}", flush=True)
    return {"sum": float(arr.sum()), "first8": arr.reshape(-1)[:8].tolist(),
            "strides": gathered.strides}


async def main() -> None:
    results = {}
    for name, path in ASSETS.items():
        results[name] = await probe(name, path)
    a, b = results["OLD_ok"], results["NEW_bad"]
    print("\n=== COMPARAISON gathered ===", flush=True)
    print(f"sum  OLD={a['sum']:.6f}  NEW={b['sum']:.6f}  equal={abs(a['sum'] - b['sum']) < 1e-3}", flush=True)
    print(f"first8 OLD={a['first8']}", flush=True)
    print(f"first8 NEW={b['first8']}", flush=True)
    print(f"strides OLD={a['strides']} NEW={b['strides']}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
