"""The kernels as `torch.library` custom ops (namespace `mgg`), with fake (shape-only) implementations.

Registered this way they are opaque, side-effect-free calls to `torch.compile`, `torch.export` and CUDA-graph
tooling: tracing needs no GPU work and does not graph-break at a kernel boundary. Everything the Python API
does is built on these, so compiled and eager runs execute the same kernels.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from . import _C
from .schedule_math import max_tiles_bound

_lib = "mgg"


@torch.library.custom_op(f"{_lib}::make_schedule", mutates_args=())
def make_schedule(offsets: Tensor, bm: int, total_rows: int) -> Tensor:
    return _C.make_schedule(offsets, bm, total_rows)


@make_schedule.register_fake
def _(offsets, bm, total_rows):
    tiles = max_tiles_bound(total_rows, offsets.shape[0] - 1, bm)
    return offsets.new_empty((tiles + 1, 4))


@torch.library.custom_op(f"{_lib}::grouped_gemm", mutates_args=())
def grouped_gemm(
    a: Tensor,
    w: Tensor,
    sched: Tensor,
    a_rows: Optional[Tensor],
    c_rows: Optional[Tensor],
    row_scale: Optional[Tensor],
    out_rows: int,
    slots: int,
    config: int,
    w_nk: bool,
    epilogue: int,
) -> Tensor:
    n = w.shape[1] if w_nk else w.shape[2]
    out = torch.empty(out_rows, n // 2 if epilogue == 1 else n, dtype=a.dtype, device=a.device)
    _C.grouped_gemm(a, w, sched, out, a_rows, c_rows, row_scale, slots, config, w_nk, epilogue)
    return out


@grouped_gemm.register_fake
def _(a, w, sched, a_rows, c_rows, row_scale, out_rows, slots, config, w_nk, epilogue):
    n = w.shape[1] if w_nk else w.shape[2]
    return a.new_empty((out_rows, n // 2 if epilogue == 1 else n))


@torch.library.custom_op(f"{_lib}::wgrad", mutates_args=())
def wgrad(
    p: Tensor, q: Tensor, offsets: Tensor, p_rows: Optional[Tensor], q_rows: Optional[Tensor], slots: int, config: int
) -> Tensor:
    out = torch.empty(offsets.shape[0] - 1, p.shape[1], q.shape[1], dtype=p.dtype, device=p.device)
    _C.wgrad(p, q, offsets, out, p_rows, q_rows, slots, config)
    return out


@wgrad.register_fake
def _(p, q, offsets, p_rows, q_rows, slots, config):
    return p.new_empty((offsets.shape[0] - 1, p.shape[1], q.shape[1]))


@torch.library.custom_op(f"{_lib}::route_permute", mutates_args=())
def route_permute(
    topk_ids: Tensor, num_experts: int, weights: Optional[Tensor]
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    offsets, order, a_rows, sorted_w = _C.route_permute(topk_ids, num_experts, weights)
    return offsets, order, a_rows, sorted_w


@route_permute.register_fake
def _(topk_ids, num_experts, weights):
    n = topk_ids.numel()
    return (
        topk_ids.new_empty(num_experts + 1),
        topk_ids.new_empty(n),
        topk_ids.new_empty(n),
        topk_ids.new_empty(n, dtype=torch.float32)
        if weights is not None
        else topk_ids.new_empty(0, dtype=torch.float32),
    )


@torch.library.custom_op(f"{_lib}::combine", mutates_args=())
def combine(out: Tensor, topk: int) -> Tensor:
    return _C.combine(out, topk)


@combine.register_fake
def _(out, topk):
    return out.new_empty((out.shape[0] // topk, out.shape[1]))


@torch.library.custom_op(f"{_lib}::combine_weighted", mutates_args=())
def combine_weighted(o: Tensor, w: Tensor, topk: int) -> Tensor:
    return _C.combine_weighted(o, w, topk)


@combine_weighted.register_fake
def _(o, w, topk):
    return o.new_empty((o.shape[0] // topk, o.shape[1]))


@torch.library.custom_op(f"{_lib}::swiglu_fwd", mutates_args=())
def swiglu_fwd(gu: Tensor, scale: Optional[Tensor]) -> Tensor:
    return _C.swiglu_fwd(gu, scale)


@swiglu_fwd.register_fake
def _(gu, scale):
    return gu.new_empty((gu.shape[0], gu.shape[1] // 2))


@torch.library.custom_op(f"{_lib}::swiglu_bwd", mutates_args=())
def swiglu_bwd(gu: Tensor, d_act: Tensor) -> Tensor:
    return _C.swiglu_bwd(gu, d_act)


@swiglu_bwd.register_fake
def _(gu, d_act):
    return torch.empty_like(gu)


@torch.library.custom_op(f"{_lib}::dot_rows", mutates_args=())
def dot_rows(dy: Tensor, o: Tensor, topk: int) -> Tensor:
    return _C.dot_rows(dy, o, topk)


@dot_rows.register_fake
def _(dy, o, topk):
    return dy.new_empty((dy.shape[0], topk), dtype=torch.float32)
