"""Grouped GEMM kernels for mixture-of-experts layers (FP16 / BF16, Ampere tensor cores)."""

from __future__ import annotations

import math
import os
from typing import Optional, Union

import torch

from . import _C, ops
from . import tune as _tune
from .tune import autotune, clear_tuning, load_tuning, save_tuning

__all__ = [
    "grouped_gemm",
    "make_schedule",
    "Schedule",
    "config_desc",
    "num_configs",
    "select_config",
    "kernel_info",
    "config_supported",
    "wgrad",
    "select_wgrad_config",
    "wgrad_config_desc",
    "autotune",
    "save_tuning",
    "load_tuning",
    "clear_tuning",
    "set_debug",
]

_EPI = {"plain": 0, "swiglu": 1}
_DEBUG = os.environ.get("MGG_DEBUG", "0") not in ("", "0")


def set_debug(enabled: bool) -> None:
    """With debug on, index tensors are validated before every launch (this synchronizes with the GPU).

    The kernels trust the *values* in `a_rows` / `c_rows` / `offsets`: checking them costs a device-to-host
    read, which would break CUDA-graph capture and add latency. Turn this on (or set MGG_DEBUG=1) while
    developing a router or when a result looks wrong.
    """
    global _DEBUG
    _DEBUG = bool(enabled)


def _check_indices(name: str, idx: Optional[torch.Tensor], upper: int, count: int) -> None:
    if idx is None or count == 0:
        return
    head = idx[:count]
    lo, hi = int(head.min()), int(head.max())
    if lo < 0 or hi >= upper:
        raise IndexError(f"{name} holds values in [{lo}, {hi}] but must lie in [0, {upper})")


def _check_offsets(offsets: torch.Tensor, slots: int) -> None:
    off = offsets.tolist()
    if off[0] != 0 or any(b < a for a, b in zip(off, off[1:])) or off[-1] > slots:
        raise ValueError(f"offsets must start at 0, be non-decreasing and end at most at slots={slots}: {off[:8]}...")


def num_configs() -> int:
    return _C.num_configs()


def config_desc(cfg: int) -> dict:
    keys = ("bm", "bn", "bk", "warps_m", "warps_n", "stages", "group_m")
    return dict(zip(keys, _C.config_desc(cfg)))


def config_supported(cfg: int, device: Optional[int] = None) -> bool:
    """False when the tile configuration needs more shared memory than the GPU allows per block."""
    return _C.config_supported(cfg, torch.cuda.current_device() if device is None else device)


def kernel_info(dtype: torch.dtype, cfg: int, *, epilogue: str = "plain", w_nk: bool = True) -> dict:
    """Registers per thread, local-memory (spill) bytes, shared bytes and threads of one kernel."""
    regs, local, smem, threads = _C.kernel_info(dtype, _EPI[epilogue], cfg, w_nk)
    return {"regs": regs, "local_bytes": local, "smem_bytes": smem, "threads": threads}


class Schedule:
    """Tile table for one routing: which expert and rows each GEMM block works on.

    Built on the GPU from the cumulative expert offsets, with no host synchronization, and
    reusable by every GEMM of a layer that uses the same tile height `bm`.
    """

    def __init__(self, offsets: torch.Tensor, bm: int, slots: int):
        self.bm, self.slots, self.num_experts = bm, slots, offsets.numel() - 1
        self.table = ops.make_schedule(offsets, bm, slots)


def make_schedule(offsets: torch.Tensor, bm: int, slots: int) -> Schedule:
    return Schedule(offsets, bm, slots)


# Static tile-configuration rules, fitted by bench/fit_heuristic.py to A100-80GB sweeps over five MoE models
# (results/gemm_sweep_fit.csv):
# round(2 * log2(rows per expert)) -> configuration id. Separate tables because the fused SwiGLU epilogue
# prefers different tiles. `autotune` / config="tune" replaces the rule with a measurement on the real shapes.
_RULE_PLAIN: dict[int, int] = {
    4: 6,  # ~4
    6: 6,  # ~8
    7: 6,  # ~11
    8: 6,  # ~16
    10: 6,  # ~32
    11: 12,  # ~45
    12: 12,  # ~64
    14: 8,  # ~128
    15: 4,  # ~181
    16: 0,  # ~256
    18: 0,  # ~512
    19: 0,  # ~724
    20: 0,  # ~1024
    22: 0,  # ~2048
    23: 0,  # ~2896
    24: 0,  # ~4096
    26: 0,  # ~8192
}
_RULE_SWIGLU: dict[int, int] = {
    4: 6,  # ~4
    6: 6,  # ~8
    7: 6,  # ~11
    8: 6,  # ~16
    10: 6,  # ~32
    11: 12,  # ~45
    12: 12,  # ~64
    14: 12,  # ~128
    15: 4,  # ~181
    16: 0,  # ~256
    18: 1,  # ~512
    19: 1,  # ~724
    20: 1,  # ~1024
    22: 1,  # ~2048
    23: 1,  # ~2896
    24: 1,  # ~4096
    26: 1,  # ~8192
}


def _lookup(rule: dict[int, int], avg: float, default: int) -> int:
    if not rule:
        return default
    bucket = round(2 * math.log2(max(avg, 1.0)))
    nearest = min(rule, key=lambda b: abs(b - bucket))
    return rule[nearest]


def select_config(slots: int, num_experts: int, n: int, k: int, epilogue: str = "plain") -> int:
    """Pick a tile configuration from the average number of rows per expert (a fitted static rule)."""
    avg = slots / max(num_experts, 1)
    table = _RULE_SWIGLU if epilogue == "swiglu" else _RULE_PLAIN
    return _closest_supported(_lookup(table, avg, _fallback_rule(avg)))


def _fallback_rule(avg: float) -> int:
    for limit, cfg in ((12, 7), (24, 6), (48, 5), (96, 4), (192, 3), (512, 2)):
        if avg < limit:
            return cfg
    return 0


def _closest_supported(cfg: int) -> int:
    """`cfg` if this GPU can run it, else the supported configuration with the nearest tile shape
    (large-shared-memory tiles are absent on consumer GPUs)."""
    if config_supported(cfg):
        return cfg
    want = config_desc(cfg)

    def distance(c: int) -> tuple[float, int]:
        d = config_desc(c)
        return abs(math.log2(d["bm"] / want["bm"])) + abs(math.log2(d["bn"] / want["bn"])), -d["stages"]

    candidates = [c for c in range(num_configs()) if config_supported(c)]
    if not candidates:
        raise RuntimeError("no tile configuration fits this GPU")
    return min(candidates, key=distance)


def grouped_gemm(
    a: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
    *,
    a_rows: Optional[torch.Tensor] = None,
    c_rows: Optional[torch.Tensor] = None,
    row_scale: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    out_rows: Optional[int] = None,
    slots: Optional[int] = None,
    config: Optional[Union[int, str]] = None,
    w_nk: bool = True,
    epilogue: str = "plain",
    schedule: Optional[Schedule] = None,
) -> torch.Tensor:
    """Per-expert matmul in one launch.

    Rows `offsets[g]:offsets[g+1]` of the (sorted) token dimension are multiplied by expert g's
    weight: `out[rows] = a[rows] @ w[g].T` (`w_nk`, w is [E, N, K]) or `a[rows] @ w[g]` (w is [E, K, N]).

    a_rows     int32 [slots]: gather, so row `slot` of the product reads `a[a_rows[slot]]`.
    c_rows     int32 [slots]: scatter, so the result of `slot` is written to `out[c_rows[slot]]`.
    row_scale  float32 [slots]: each output row is multiplied by its scale (routing weight).
    epilogue   "swiglu": w stacks gate and up projections as [E, 2I, K]; the output is
               silu(a @ gate.T) * (a @ up.T) with I columns.
    config     tile configuration id; None picks the tuned one if `autotune` has seen this problem class and
               otherwise a static rule; "tune" times every configuration once and caches the winner.
    slots      rows of the sorted token dimension (an upper bound on offsets[-1]); defaults to
               a.shape[0] (or a_rows.numel() when gathering).
    """
    E = w.shape[0]
    if offsets.dtype != torch.int32 or offsets.numel() != E + 1:
        raise ValueError(f"offsets must be int32 with E+1={E + 1} entries")
    if slots is None:
        slots = a_rows.numel() if a_rows is not None else a.shape[0]
    n = w.shape[1] if w_nk else w.shape[2]
    k = w.shape[2] if w_nk else w.shape[1]
    if config == "tune":
        config = autotune(a, w, offsets, slots=slots, a_rows=a_rows, w_nk=w_nk, epilogue=epilogue)
    elif config is None:
        config = _tune.lookup(E, n, k, slots, a.dtype, w_nk, epilogue)
        if config is None:
            config = select_config(slots, E, n, k, epilogue)
    bm = config_desc(config)["bm"]
    if schedule is None:
        schedule = Schedule(offsets, bm, slots)
    elif schedule.bm != bm or schedule.slots < slots or schedule.num_experts != E:
        raise ValueError("schedule was built for a different tile height, expert count or row count")
    if _DEBUG:
        _check_offsets(offsets, slots)
        _check_indices("a_rows", a_rows, a.shape[0], slots)
        if c_rows is not None:
            _check_indices("c_rows", c_rows, out.shape[0] if out is not None else out_rows or slots, slots)
    if out is None:
        rows = out_rows if out_rows is not None else slots
        return ops.grouped_gemm(
            a, w, schedule.table, a_rows, c_rows, row_scale, rows, slots, config, w_nk, _EPI[epilogue]
        )
    _C.grouped_gemm(a, w, schedule.table, out, a_rows, c_rows, row_scale, slots, config, w_nk, _EPI[epilogue])
    return out


def wgrad_config_desc(cfg: int) -> dict:
    keys = ("bm", "bn", "bk", "warps_m", "warps_n", "stages", "group_m")
    return dict(zip(keys, _C.wgrad_config_desc(cfg)))


def select_wgrad_config(slots: int, num_experts: int, r: int, c: int) -> int:
    for cfg in (0, 3, 4):
        if _C.wgrad_config_supported(cfg, torch.cuda.current_device()):
            return cfg
    raise RuntimeError("no weight-gradient configuration fits this GPU")


def wgrad(
    p: torch.Tensor,
    q: torch.Tensor,
    offsets: torch.Tensor,
    *,
    p_rows: Optional[torch.Tensor] = None,
    q_rows: Optional[torch.Tensor] = None,
    slots: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    config: Optional[int] = None,
) -> torch.Tensor:
    """Per-expert weight gradient: out[g] = p[rows of g].T @ q[rows of g], shape [E, R, C].

    Rows `offsets[g]:offsets[g+1]` of the sorted token dimension belong to expert g; `p` ([*, R]) and
    `q` ([*, C]) are read in that order, or through `p_rows` / `q_rows` (gather). An expert with no
    rows gets a zero gradient.
    """
    E = offsets.numel() - 1
    if slots is None:
        slots = (p_rows if p_rows is not None else p).shape[0]
    if config is None:
        config = select_wgrad_config(slots, E, p.shape[1], q.shape[1])
    if out is None:
        return ops.wgrad(p, q, offsets, p_rows, q_rows, slots, config)
    _C.wgrad(p, q, offsets, out, p_rows, q_rows, slots, config)
    return out
