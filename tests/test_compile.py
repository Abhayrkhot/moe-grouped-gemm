import pytest
import torch
from _ref import make_routing
from test_routing import make_ids

import mgg
from mgg import moe, ops

FAKE_AND_SCHEMA = ("test_schema", "test_faketensor")


def test_ops_match_their_fake_implementations():
    """torch.library.opcheck runs each op for real and on fake tensors and compares shapes, dtypes and strides."""
    torch.manual_seed(0)
    offsets, slots = make_routing([30, 0, 50, 21])
    a = torch.randn(slots, 64, device="cuda").half()
    w = torch.randn(4, 96, 64, device="cuda").half()
    sched = ops.make_schedule(offsets, 64, slots)
    torch.library.opcheck(ops.make_schedule, (offsets, 64, slots), test_utils=FAKE_AND_SCHEMA)
    torch.library.opcheck(
        ops.grouped_gemm, (a, w, sched, None, None, None, slots, slots, 4, True, 0), test_utils=FAKE_AND_SCHEMA
    )
    gu = torch.randn(slots, 128, device="cuda").half()
    torch.library.opcheck(ops.swiglu_fwd, (gu, None), test_utils=FAKE_AND_SCHEMA)
    torch.library.opcheck(
        ops.swiglu_bwd, (gu, torch.randn(slots, 64, device="cuda").half()), test_utils=FAKE_AND_SCHEMA
    )
    out = torch.randn(40 * 2, 64, device="cuda").half()
    torch.library.opcheck(ops.combine, (out, 2), test_utils=FAKE_AND_SCHEMA)
    torch.library.opcheck(ops.combine_weighted, (out, torch.rand(80, device="cuda"), 2), test_utils=FAKE_AND_SCHEMA)
    torch.library.opcheck(ops.dot_rows, (torch.randn(40, 64, device="cuda").half(), out, 2), test_utils=FAKE_AND_SCHEMA)
    ids = make_ids(40, 2, 8)
    torch.library.opcheck(ops.route_permute, (ids, 8, torch.rand(40, 2, device="cuda")), test_utils=FAKE_AND_SCHEMA)
    torch.library.opcheck(
        ops.wgrad,
        (a, torch.randn(slots, 96, device="cuda").half(), offsets, None, None, slots, 0),
        test_utils=FAKE_AND_SCHEMA,
    )


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_compiled_forward_and_backward_match_eager(backend):
    torch.manual_seed(1)
    T, E, topk, H, I = 200, 8, 2, 128, 160
    dtype = torch.bfloat16
    x = (torch.randn(T, H, device="cuda") * 0.5).to(dtype).requires_grad_()
    wu = (torch.randn(E, 2 * I, H, device="cuda") * 0.05).to(dtype).requires_grad_()
    wd = (torch.randn(E, H, I, device="cuda") * 0.05).to(dtype).requires_grad_()
    ids = make_ids(T, topk, E, 1.0)
    wt = torch.softmax(torch.randn(T, topk, device="cuda"), dim=-1).requires_grad_()
    dy = torch.randn(T, H, device="cuda").to(dtype)

    def run(fn):
        for t in (x, wu, wd, wt):
            t.grad = None
        y = fn(x, ids, wt, wu, wd)
        y.backward(dy)
        return y.detach().clone(), [t.grad.clone() for t in (x, wu, wd, wt)]

    y_e, g_e = run(moe.moe)
    y_c, g_c = run(torch.compile(moe.moe, backend=backend))
    assert torch.equal(y_e, y_c)  # same kernels, same order: bit-identical
    for a, b in zip(g_e, g_c):
        assert torch.equal(a, b)


def test_forward_is_bitwise_deterministic_run_to_run():
    torch.manual_seed(2)
    T, E, topk, H, I = 300, 16, 4, 128, 96
    x = torch.randn(T, H, device="cuda").half()
    wu = (torch.randn(E, 2 * I, H, device="cuda") * 0.05).half()
    wd = (torch.randn(E, H, I, device="cuda") * 0.05).half()
    ids = make_ids(T, topk, E, 1.0)
    wt = torch.softmax(torch.randn(T, topk, device="cuda"), dim=-1)
    first = moe.moe_forward(x, ids, wt, wu, wd)
    for _ in range(5):
        assert torch.equal(first, moe.moe_forward(x, ids, wt, wu, wd))
    # and the weight gradients, which reduce over each expert's tokens, do not depend on scheduling order either
    r = moe.route(ids, E, wt)
    dy = torch.randn(T, H, device="cuda").half()
    g1 = mgg.wgrad(dy, x, r.offsets, p_rows=r.a_rows, q_rows=r.a_rows)
    for _ in range(5):
        assert torch.equal(g1, mgg.wgrad(dy, x, r.offsets, p_rows=r.a_rows, q_rows=r.a_rows))
