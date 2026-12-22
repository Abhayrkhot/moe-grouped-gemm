import pytest
import torch

import mgg
from mgg import moe


def make_ids(T, topk, E, skew=0.0, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    p = torch.ones(E, device="cuda") if skew == 0 else 1.0 / torch.arange(1, E + 1, device="cuda").float() ** skew
    scores = torch.rand(T, E, device="cuda", generator=g) * p  # distinct experts per token
    return scores.topk(min(topk, E), dim=1).indices.to(torch.int32)


@pytest.mark.parametrize(
    "T,topk,E",
    [
        (1, 1, 1),
        (1, 2, 8),
        (7, 2, 8),
        (100, 6, 64),
        (683, 6, 64),
        (2049, 8, 128),
        (5000, 2, 8),
        (20000, 8, 257),
        (300, 8, 1024),
    ],
)
@pytest.mark.parametrize("skew", [0.0, 1.5])
def test_route_matches_stable_argsort(T, topk, E, skew):
    ids = make_ids(T, topk, E, skew)
    w = torch.rand(T, ids.shape[1], device="cuda")
    r = moe.route(ids, E, w)
    flat = ids.flatten().long()
    order = torch.argsort(flat, stable=True)
    assert torch.equal(r.order.long(), order)
    assert torch.equal(r.a_rows.long(), order // ids.shape[1])
    counts = torch.bincount(flat, minlength=E)
    assert torch.equal(r.offsets.long(), torch.cat([counts.new_zeros(1), counts.cumsum(0)]))
    assert torch.equal(r.sorted_weights, w.flatten()[order])


def test_route_accepts_int64_and_no_weights():
    ids = make_ids(50, 2, 8).long()
    r = moe.route(ids, 8)
    assert r.sorted_weights is None and r.order.dtype == torch.int32


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("topk,H", [(1, 64), (2, 128), (8, 200)])
def test_combine(dtype, topk, H):
    out = torch.randn(31 * topk, H, device="cuda").to(dtype)
    y = moe.combine(out, topk)
    ref = out.double().reshape(31, topk, H).sum(1)
    assert (y.double() - ref).abs().max().item() <= ref.abs().max().item() * 2.0**-8


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "T,E,topk,H,I,skew",
    [(64, 8, 2, 128, 192, 0.0), (500, 16, 4, 256, 320, 1.0), (3, 64, 6, 128, 96, 0.0), (1200, 32, 8, 192, 128, 1.5)],
)
def test_moe_forward(dtype, T, E, topk, H, I, skew):
    torch.manual_seed(0)
    x = (torch.randn(T, H, device="cuda") * 0.5).to(dtype)
    w_up = (torch.randn(E, 2 * I, H, device="cuda") * 0.05).to(dtype)
    w_down = (torch.randn(E, H, I, device="cuda") * 0.05).to(dtype)
    ids = make_ids(T, topk, E, skew)
    wts = torch.softmax(torch.randn(T, ids.shape[1], device="cuda"), dim=-1)
    y = moe.moe_forward(x, ids, wts, w_up, w_down)
    ref = moe.moe_reference(x, ids, wts, w_up, w_down)
    eager = moe.moe_reference(x, ids, wts, w_up, w_down, dtype=dtype).double()
    err = (y.double() - ref).abs().max().item()
    base = (eager - ref).abs().max().item()
    assert err <= 2 * base + ref.abs().max().item() * 2.0**-8, f"err {err:.4g} vs eager {base:.4g}"


def test_forward_has_no_host_sync_and_graph_capturable():
    T, E, topk, H, I = 256, 16, 4, 128, 128
    x = torch.randn(T, H, device="cuda").half()
    w_up = (torch.randn(E, 2 * I, H, device="cuda") * 0.05).half()
    w_down = (torch.randn(E, H, I, device="cuda") * 0.05).half()
    ids = make_ids(T, topk, E).contiguous()
    wts = torch.softmax(torch.randn(T, topk, device="cuda"), dim=-1)
    moe.moe_forward(x, ids, wts, w_up, w_down)  # warm up (loads kernels, sets smem attributes)
    torch.cuda.set_sync_debug_mode("error")
    try:
        moe.moe_forward(x, ids, wts, w_up, w_down)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    s_ids, s_wts = ids.clone(), wts.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = moe.moe_forward(x, s_ids, s_wts, w_up, w_down)
    for seed in (1, 2):  # replay with different routings through the same graph
        new_ids = make_ids(T, topk, E, skew=1.0, seed=seed)
        s_ids.copy_(new_ids)
        g.replay()
        ref = moe.moe_reference(x, new_ids, s_wts, w_up, w_down)
        assert (y.double() - ref).abs().max().item() <= ref.abs().max().item() * 2.0**-7


def test_bad_expert_ids_are_clamped_and_reported_in_debug_mode():
    ids = torch.tensor([[0, 5], [3, 99], [-2, 1]], dtype=torch.int32, device="cuda")
    r = moe.route(ids, 8)  # out-of-range ids must not fault; they land in the nearest valid expert
    torch.cuda.synchronize()
    assert r.offsets[-1].item() == ids.numel()
    mgg.set_debug(True)
    try:
        with pytest.raises(IndexError):
            moe.route(ids, 8)
    finally:
        mgg.set_debug(False)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_unfused_swiglu_path_matches_fused(dtype):
    torch.manual_seed(3)
    T, E, topk, H, I = 300, 16, 4, 128, 96
    x = (torch.randn(T, H, device="cuda") * 0.5).to(dtype)
    wu = (torch.randn(E, 2 * I, H, device="cuda") * 0.05).to(dtype)
    wd = (torch.randn(E, H, I, device="cuda") * 0.05).to(dtype)
    ids = make_ids(T, topk, E, 1.0)
    wt = torch.softmax(torch.randn(T, topk, device="cuda"), dim=-1)
    ref = moe.moe_reference(x, ids, wt, wu, wd)
    for fused in (True, False):
        y = moe.moe_forward(x, ids, wt, wu, wd, fuse_swiglu=fused)
        assert (y.double() - ref).abs().max().item() <= ref.abs().max().item() * 2.0**-7
