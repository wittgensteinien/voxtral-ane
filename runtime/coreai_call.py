"""Safe Core AI InferenceFunction invocation that releases output IOSurfaces.

Apple's Core AI Python runtime (`_InferenceFunction.__call__`) can retain its
internal `_asyncio.Future` and raw result dict after `await`, keeping every
output `_NDArray` (and its backing IOSurface) alive until process exit. During
long streaming sessions (~3,200+ steps / ~4 minutes of audio), that exhausts
the per-process IOSurface limit and terminates with SIGTRAP.

Invoking `fn._function(...)` directly, wrapping each returned `_NDArray`, and
clearing the raw result dict releases those references immediately while
preserving exact behavior. Mock/fake functions without `_function` fall back to
`await fn(inputs=..., state=...)`.
"""
from __future__ import annotations

from typing import Any


async def invoke_coreai_function(
    fn: Any,
    *,
    inputs: dict[str, Any],
    state: dict[str, Any],
    ndarray_cls: Any = None,
) -> dict[str, Any]:
    """Call a Core AI `InferenceFunction` and clear its retained raw result dict."""
    raw_fn = getattr(fn, "_function", None)
    if raw_fn is None or ndarray_cls is None or not hasattr(ndarray_cls, "_wrap"):
        return await fn(inputs=inputs, state=state)
    if not all(hasattr(value, "_tensor") for value in inputs.values()) or not all(
        hasattr(value, "_tensor") for value in state.values()
    ):
        return await fn(inputs=inputs, state=state)

    raw_inputs = {key: value._tensor for key, value in inputs.items()}
    raw_state = {key: value._tensor for key, value in state.items()}
    raw_results = await raw_fn(inputs=raw_inputs, state=raw_state)
    out: dict[str, Any] = {}
    try:
        for key, value in raw_results.items():
            if hasattr(value, "to_dlpack"):
                out[key] = ndarray_cls._wrap(value)
            else:
                out[key] = value
    finally:
        if isinstance(raw_results, dict):
            raw_results.clear()
    return out
