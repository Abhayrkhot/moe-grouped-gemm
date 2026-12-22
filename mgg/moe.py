"""A complete MoE feed-forward block on the grouped GEMM kernels.

    routing -> (gather + up/gate GEMM + SwiGLU) -> (down GEMM + routing weight + scatter) -> combine

Six launches, none of which synchronizes with the host, so the whole forward can be captured in a
CUDA graph and replayed with different routings. Tokens are never permuted in memory: the first GEMM
reads them through an index and the second writes its rows straight into (token, k) order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from . import Schedule, config_desc, grouped_gemm, ops, select_config, wgrad


def _is_debug() -> bool:
    from . import _DEBUG  # read at call time: set_debug() rebinds it

    return _DEBUG


__all__ = ["Routing", "route", "combine", "moe_forward", "moe", "moe_reference"]


@dataclass
class Routing:
    offsets: torch.Tensor  # int32 [E+1]: expert g owns sorted slots offsets[g]:offsets[g+1]
    order: torch.Tensor  # int32 [T*topk]: sorted slot -> flat (token * topk + k) index
    a_rows: torch.Tensor  # int32 [T*topk]: sorted slot -> source token
    sorted_weights: Optional[torch.Tensor]  # float32 [T*topk] in sorted order
    topk: int
    num_experts: int

    @property
    def slots(self) -> int:
        return self.order.numel()


def route(topk_ids: torch.Tensor, num_experts: int, weights: Optional[torch.Tensor] = None) -> Routing:
    """Stable counting sort of the (token, k) pairs by expert; same layout as
    `torch.argsort(topk_ids.flatten(), stable=True)`."""
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    topk_ids = topk_ids.contiguous()
    if _is_debug() and topk_ids.numel():
        lo, hi = int(topk_ids.min()), int(topk_ids.max())
        if lo < 0 or hi >= num_experts:
            raise IndexError(f"topk_ids holds values in [{lo}, {hi}] but must lie in [0, {num_experts})")
    if weights is not None:
        weights = weights.to(torch.float32).contiguous()
    offsets, order, a_rows, sw = ops.route_permute(topk_ids, num_experts, weights)
    return Routing(offsets, order, a_rows, sw if weights is not None else None, topk_ids.shape[1], num_experts)


def combine(out: torch.Tensor, topk: int) -> torch.Tensor:
    """Sum the topk rows of each token (rows in (token, k) order) with FP32 accumulation."""
    return ops.combine(out.contiguous(), topk)


def moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    config_up: Optional[int] = None,
    config_down: Optional[int] = None,
    fuse_swiglu: bool = True,
) -> torch.Tensor:
    """y[t] = sum_k topk_weights[t, k] * down_e(silu(gate_e x[t]) * up_e x[t]),  e = topk_ids[t, k].

    x [T, H]; w_up [E, 2I, H] (gate rows first, then up rows); w_down [E, H, I].

    fuse_swiglu  apply SwiGLU in the up GEMM's epilogue (default): no [slots, 2I] intermediate and no activation
                 pass. Measured on an A100 it is 1-3% faster at decode sizes and up to 9% slower at large prefill
                 batches (where the extra epilogue work is not hidden); pass False there if the memory allows.
    """
    T, H = x.shape
    E, two_i, h2 = w_up.shape
    I = two_i // 2
    if h2 != H or w_down.shape != (E, H, I):
        raise ValueError(f"shape mismatch: x {tuple(x.shape)}, w_up {tuple(w_up.shape)}, w_down {tuple(w_down.shape)}")
    r = route(topk_ids, E, topk_weights)
    slots = r.slots
    cfg_up = (
        config_up if config_up is not None else select_config(slots, E, two_i, H, "swiglu" if fuse_swiglu else "plain")
    )
    cfg_dn = config_down if config_down is not None else select_config(slots, E, H, I)
    s_up = Schedule(r.offsets, config_desc(cfg_up)["bm"], slots)
    s_dn = s_up if config_desc(cfg_dn)["bm"] == s_up.bm else Schedule(r.offsets, config_desc(cfg_dn)["bm"], slots)
    if fuse_swiglu:
        h = grouped_gemm(
            x, w_up, r.offsets, a_rows=r.a_rows, slots=slots, config=cfg_up, epilogue="swiglu", schedule=s_up
        )
    else:
        gu = grouped_gemm(x, w_up, r.offsets, a_rows=r.a_rows, slots=slots, config=cfg_up, schedule=s_up)
        h = ops.swiglu_fwd(gu, None)
    out = grouped_gemm(
        h,
        w_down,
        r.offsets,
        c_rows=r.order,
        row_scale=r.sorted_weights,
        out_rows=slots,
        slots=slots,
        config=cfg_dn,
        schedule=s_dn,
    )
    return combine(out, r.topk)


def moe_reference(x, topk_ids, topk_weights, w_up, w_down, dtype=torch.float64):
    """Straightforward per-expert loop in `dtype` (float64 for the oracle, the model dtype for the
    eager baseline: what a Hugging Face-style MoE block does)."""
    T, H = x.shape
    E, two_i, _ = w_up.shape
    I = two_i // 2
    y = torch.zeros(T, H, dtype=dtype, device=x.device)
    xs, wu, wd = x.to(dtype), w_up.to(dtype), w_down.to(dtype)
    ids, wts = topk_ids.long(), topk_weights.to(dtype)
    for e in range(E):
        tok, k = torch.nonzero(ids == e, as_tuple=True)
        if tok.numel() == 0:
            continue
        gu = xs[tok] @ wu[e].T
        h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
        y.index_add_(0, tok, (h @ wd[e].T) * wts[tok, k, None])
    return y


class _MoEFunction(torch.autograd.Function):
    """Differentiable MoE block. Forward keeps the up/gate activations and the per-expert outputs for the
    backward; every gradient GEMM is one grouped launch over all experts."""

    @staticmethod
    def forward(ctx, x, topk_weights, w_up, w_down, topk_ids):
        E, two_i, H = w_up.shape
        r = route(topk_ids, E, topk_weights)
        slots = r.slots
        cfg_up = select_config(slots, E, two_i, H)
        cfg_dn = select_config(slots, E, H, two_i // 2)
        s_up = Schedule(r.offsets, config_desc(cfg_up)["bm"], slots)
        s_dn = s_up if config_desc(cfg_dn)["bm"] == s_up.bm else Schedule(r.offsets, config_desc(cfg_dn)["bm"], slots)
        gu = grouped_gemm(x, w_up, r.offsets, a_rows=r.a_rows, slots=slots, config=cfg_up, schedule=s_up)
        act = ops.swiglu_fwd(gu, None)
        o = grouped_gemm(
            act, w_down, r.offsets, c_rows=r.order, out_rows=slots, slots=slots, config=cfg_dn, schedule=s_dn
        )
        w32 = topk_weights.to(torch.float32).contiguous()
        y = ops.combine_weighted(o, w32.reshape(-1), r.topk)
        ctx.save_for_backward(x, w_up, w_down, gu, o, r.offsets, r.order, r.a_rows, r.sorted_weights, w32)
        ctx.topk, ctx.w_dtype = r.topk, topk_weights.dtype
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w_up, w_down, gu, o, offsets, order, a_rows, sorted_w, w32 = ctx.saved_tensors
        dy = dy.contiguous()
        E, two_i, H = w_up.shape
        slots, topk = order.numel(), ctx.topk
        need_x, need_w, need_up, need_down = ctx.needs_input_grad[:4]
        # d act[slot] = w[slot] * (dy[token] @ w_down[e]);  w_down is [E, H, I] = [K][N] per expert
        d_act = grouped_gemm(dy, w_down, offsets, a_rows=a_rows, row_scale=sorted_w, slots=slots, w_nk=False)
        d_gu = ops.swiglu_bwd(gu, d_act)
        dx = dw_up = dw_down = dwts = None
        if need_x:
            dx_slots = grouped_gemm(d_gu, w_up, offsets, c_rows=order, out_rows=slots, slots=slots, w_nk=False)
            dx = combine(dx_slots, topk)
        if need_up:
            dw_up = wgrad(d_gu, x, offsets, q_rows=a_rows, slots=slots)
        if need_down:
            act_s = ops.swiglu_fwd(gu, sorted_w)
            dw_down = wgrad(dy, act_s, offsets, p_rows=a_rows, slots=slots)
        if need_w:
            dwts = ops.dot_rows(dy, o, topk).to(ctx.w_dtype)
        return dx, dwts, dw_up, dw_down, None


def moe(x, topk_ids, topk_weights, w_up, w_down):
    """Differentiable `moe_forward`: gradients flow to x, topk_weights, w_up and w_down."""
    return _MoEFunction.apply(x, topk_weights, w_up, w_down, topk_ids)
