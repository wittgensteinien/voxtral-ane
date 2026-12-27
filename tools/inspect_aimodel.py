#!/usr/bin/env python3
"""Inspect a Core AI .aimodel bundle and verify Neural Engine specialization.

Usage:
    python3 tools/inspect_aimodel.py [path.aimodel]

Requirements: macOS 27+ (OS Core AI framework). This script sets
USE_OS_COREAI=1 before importing coreai: otherwise, the runtime bundled
in the wheel is used and does not support delegates (hence no compute
unit selection).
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

# Add project root to sys.path for qualified imports of canonical packages,
# whether this script is run directly or through a wrapper.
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
    print(f"Available compute units: {kinds}")
    print(
        "Specialization supported (OS Core AI): "
        f"{SpecializationOptions.is_supported()}"
    )

    opts = SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine()
    )
    print(
        f"Preferred: {opts.preferred_compute_unit_kind} | "
        f"Allowed: {[str(k) for k in opts.allowed_compute_unit_kinds]}"
    )

    print(f"\nLoading {path} ...")
    print("(1st load: on-device compilation ~30-60 s; cached afterward)")
    model = await AIModel.load(path, specialization_options=opts)
    print("Model loaded.")

    for name in model.function_names:
        fn = model.load_function(name)
        d = fn.desc
        print(f'\nFunction "{name}":')
        for label, names, desc_fn in (
            ("input", d.input_names, d.input_descriptor),
            ("output", d.output_names, d.output_descriptor),
            ("state", d.state_names, d.state_descriptor),
        ):
            for n in names:
                try:
                    desc = desc_fn(n)
                    print(f"  {label:6s} {n}: shape={desc.shape} dtype={desc.dtype}")
                except Exception as e:
                    print(f"  {label:6s} {n}: (descriptor unavailable: {e})")

    debug = model._debug_infos
    out = PROJECT_ROOT / "benchmarks" / f"{path.name}_debug_infos.json"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(debug)
    print(f"\nDebug info written to {out} ({len(debug)} bytes)")


if __name__ == "__main__":
    asyncio.run(main())
