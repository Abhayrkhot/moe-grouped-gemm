import pytest
import torch
from _ref import make_routing
from test_routing import make_ids

import mgg
from mgg import moe


def rand(*shape, dtype, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("cfg", range(mgg._C.num_wgrad_configs()))
def test_wgrad(dtype, cfg):
    if not mgg._C.wgrad_config_supported(cfg, 0):
        pytest.skip("config needs more shared memory than this GPU has")
    torch.manual_seed(cfg)
    counts = [0, 5, 31, 130, 0, 77, 1]
    offsets, slots = make_routing(counts)
    R, C = 104, 200
    p = rand(slots, R, dtype=dtype, scale=0.3)
    src = rand(40, C, dtype=dtype, scale=0.3)
    rows = torch.randint(0, 40, (slots,), device="cuda", dtype=torch.int32)
    out = mgg.wgrad(p, src, offsets, q_rows=rows, config=cfg)
    off = offsets.tolist()
    ref = torch.zeros(len(counts), R, C, dtype=torch.float64, device="cuda")
    tor = torch.zeros(len(counts), R, C, dtype=dtype, device="cuda")
    for g in range(len(counts)):
        lo, hi = off[g], off[g + 1]
        if hi > lo:
            ref[g] = p[lo:hi].double().T @ src.double()[rows[lo:hi].long()]
            tor[g] = p[lo:hi].T @ src[rows[lo:hi].long()]
    err = (out.double() - ref).abs().max().item()
    base = (tor.double() - ref).abs().max().item()
    assert err <= 2 * base + ref.abs().max().item() * 2.0**-9, f"err {err:.4g} vs torch {base:.4g}"
    for g in (0, 4):
        assert torch.count_nonzero(out[g]) == 0  # empty experts get zero gradient


def test_wgrad_p_gather():
    torch.manual_seed(1)
    offsets, slots = make_routing([20, 0, 45])
    dy = rand(33, 64, dtype=torch.float16, scale=0.3)
    q = rand(slots, 96, dtype=torch.float16, scale=0.3)
    rows = torch.randint(0, 33, (slots,), device="cuda", dtype=torch.int32)
    out = mgg.wgrad(dy, q, offsets, p_rows=rows)
    off = offsets.tolist()
    for g in range(3):
        lo, hi = off[g], off[g + 1]
        ref = (
            dy.double()[rows[lo:hi].long()].T @ q.double()[lo:hi]
            if hi > lo
            else torch.zeros(64, 96, dtype=torch.float64, device="cuda")
        )
        assert (out[g].double() - ref).abs().max().item() < 5e-2


def test_swiglu_kernels():
    gu = rand(37, 2 * 64, dtype=torch.float16, scale=1.0)
    d = rand(37, 64, dtype=torch.float16, scale=1.0)
    g, u = gu[:, :64].double(), gu[:, 64:].double()
    act = mgg._C.swiglu_fwd(gu, None)
    assert (act.double() - torch.nn.functional.silu(g) * u).abs().max().item() < 5e-3
    sc = torch.rand(37, device="cuda")
    act_s = mgg._C.swiglu_fwd(gu, sc)
    assert (act_s.double() - torch.nn.functional.silu(g) * u * sc.double()[:, None]).abs().max().item() < 5e-3
    g.requires_grad_(), u.requires_grad_()
    (torch.nn.functional.silu(g) * u * d.double()).sum().backward()
    d_gu = mgg._C.swiglu_bwd(gu, d)
    assert (d_gu[:, :64].double() - g.grad).abs().max().item() < 1e-2
    assert (d_gu[:, 64:].double() - u.grad).abs().max().item() < 1e-2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "T,E,topk,H,I,skew",
    [(64, 8, 2, 128, 192, 0.0), (400, 16, 4, 192, 128, 1.0), (5, 32, 6, 128, 64, 0.0), (900, 8, 2, 256, 320, 1.5)],
)
def test_moe_gradients(dtype, T, E, topk, H, I, skew):
    """Gradients against float64 autograd of the reference loop; 2x the error of the same
    computation done in the model dtype (the usual rule for half-precision gradients)."""
    torch.manual_seed(0)
    x0 = rand(T, H, dtype=dtype, scale=0.5)
    wu0 = rand(E, 2 * I, H, dtype=dtype, scale=0.05)
    wd0 = rand(E, H, I, dtype=dtype, scale=0.05)
    ids = make_ids(T, topk, E, skew)
    wt0 = torch.softmax(torch.randn(T, ids.shape[1], device="cuda"), dim=-1)
    dy = rand(T, H, dtype=dtype, scale=0.5)

    def grads(dt, impl):
        x, wu, wd, wt = (t.to(dt).clone().requires_grad_() for t in (x0, wu0, wd0, wt0))
        y = impl(x, ids, wt, wu, wd)
        y.backward(dy.to(dt))
        return y.detach().double(), [t.grad.double() for t in (x, wt, wu, wd)]

    y, g = grads(dtype, moe.moe)
    y64, g64 = grads(torch.float64, moe.moe_reference)
    ye, ge = grads(dtype, lambda *a: moe.moe_reference(*a, dtype=dtype))
    assert (y - y64).abs().max().item() <= 2 * (ye - y64).abs().max().item() + y64.abs().max().item() * 2.0**-8
    for name, a, b, e in zip(("dx", "dwts", "dw_up", "dw_down"), g, g64, ge):
        err = (a - b).abs().max().item()
        base = (e - b).abs().max().item()
        assert err <= 2 * base + b.abs().max().item() * 2.0**-7, f"{name}: err {err:.4g} vs eager {base:.4g}"
