"""Run-time tile-configuration autotuning with a cache keyed by problem shape.

`select_config` is a static rule fitted to A100 sweeps. When the shapes of a deployment are known,
`autotune` times every configuration the GPU supports on representative data and remembers the winner
(per expert count, N, K, dtype, layout, epilogue, and a logarithmic bucket of rows per expert), so the
cost is paid once per shape class. The cache can be saved and loaded as JSON.
"""

from __future__ import annotations

import json
import math
from typing import Optional

import torch

from . import _C

_CACHE: dict[str, int] = {}


def _key(E: int, n: int, k: int, slots: int, dtype: torch.dtype, w_nk: bool, epilogue: str) -> str:
    bucket = round(2 * math.log2(max(slots / max(E, 1), 1.0)))
    cap = torch.cuda.get_device_capability()
    return f"sm{cap[0]}{cap[1]}|{dtype}|E{E}|N{n}|K{k}|nk{int(w_nk)}|{epilogue}|rows2^{bucket / 2:.1f}"


def _time(fn, iters: int) -> float:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def autotune(
    a: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
    *,
    slots: Optional[int] = None,
    a_rows: Optional[torch.Tensor] = None,
    w_nk: bool = True,
    epilogue: str = "plain",
    iters: int = 10,
    candidates: Optional[list[int]] = None,
) -> int:
    """Return (and cache) the fastest tile configuration for this problem class, timed on the given data."""
    from . import Schedule, config_desc, config_supported, grouped_gemm, num_configs

    E = w.shape[0]
    n = w.shape[1] if w_nk else w.shape[2]
    k = w.shape[2] if w_nk else w.shape[1]
    if slots is None:
        slots = a_rows.numel() if a_rows is not None else a.shape[0]
    key = _key(E, n, k, slots, a.dtype, w_nk, epilogue)
    if key in _CACHE:
        return _CACHE[key]
    best, best_ms = None, float("inf")
    for cfg in candidates if candidates is not None else range(num_configs()):
        if not config_supported(cfg):
            continue
        sched = Schedule(offsets, config_desc(cfg)["bm"], slots)
        ms = _time(
            lambda cfg=cfg, sched=sched: grouped_gemm(
                a, w, offsets, a_rows=a_rows, slots=slots, config=cfg, w_nk=w_nk, epilogue=epilogue, schedule=sched
            ),
            iters,
        )
        if ms < best_ms:
            best, best_ms = cfg, ms
    if best is None:
        raise RuntimeError("no tile configuration fits this GPU")
    _CACHE[key] = best
    return best


def lookup(E: int, n: int, k: int, slots: int, dtype: torch.dtype, w_nk: bool, epilogue: str) -> Optional[int]:
    """The cached configuration for this problem class, if `autotune` has seen it."""
    return _CACHE.get(_key(E, n, k, slots, dtype, w_nk, epilogue))


def save_tuning(path: str) -> None:
    with open(path, "w") as f:
        json.dump(_CACHE, f, indent=1, sort_keys=True)


def load_tuning(path: str) -> None:
    with open(path) as f:
        _CACHE.update({k: int(v) for k, v in json.load(f).items()})


def clear_tuning() -> None:
    _CACHE.clear()


__all__ = ["autotune", "lookup", "save_tuning", "load_tuning", "clear_tuning", "_C"]
