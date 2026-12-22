import pytest
import torch
from _ref import assert_close, make_routing, ref_grouped, torch_grouped

import mgg

DTYPES = [torch.float16, torch.bfloat16]
CONFIGS = [c for c in range(mgg.num_configs()) if not torch.cuda.is_available() or mgg.config_supported(c)]


def rand(*shape, dtype, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cfg", CONFIGS)
@pytest.mark.parametrize("w_nk", [True, False])
def test_every_config(dtype, cfg, w_nk):
    torch.manual_seed(cfg)
    counts = [0, 1, 7, 128, 129, 300, 0, 33]
    offsets, slots = make_routing(counts)
    N, K = 200, 328  # neither a multiple of any tile, K has a partial slab
    a = rand(slots, K, dtype=dtype, scale=0.3)
    w = rand(len(counts), N, K, dtype=dtype, scale=0.1) if w_nk else rand(len(counts), K, N, dtype=dtype, scale=0.1)
    out = mgg.grouped_gemm(a, w, offsets, config=cfg, w_nk=w_nk)
    assert_close(out, ref_grouped(a, w, offsets, w_nk), torch_grouped(a, w, offsets, w_nk), f"cfg {cfg}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_gather_scatter_scale(dtype):
    torch.manual_seed(1)
    E, T, topk, K, N = 6, 90, 2, 128, 160
    x = rand(T, K, dtype=dtype, scale=0.3)
    w = rand(E, N, K, dtype=dtype, scale=0.1)
    experts = torch.stack([torch.randperm(E)[:topk] for _ in range(T)]).cuda()  # [T, topk]
    flat = experts.reshape(-1)
    order = torch.argsort(flat, stable=True)  # sorted slot -> flat (token, k) index
    counts = torch.bincount(flat, minlength=E).tolist()
    offsets, slots = make_routing(counts)
    a_rows = (order // topk).to(torch.int32)
    c_rows = order.to(torch.int32)
    scale = torch.rand(slots, device="cuda")
    out = mgg.grouped_gemm(x, w, offsets, a_rows=a_rows, c_rows=c_rows, row_scale=scale, out_rows=slots, config=3)
    ref_sorted = ref_grouped(x, w, offsets, True, a_rows) * scale.double()[:, None]
    ref = torch.zeros_like(ref_sorted)
    ref[order] = ref_sorted
    tref = torch.zeros_like(ref)
    tref[order] = torch_grouped(x[a_rows.long()], w, offsets).double() * scale.double()[:, None]
    assert_close(out, ref, tref, "gather/scatter/scale")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cfg", CONFIGS)
@pytest.mark.parametrize("w_nk", [True, False])
def test_swiglu(dtype, cfg, w_nk):
    torch.manual_seed(2)
    counts = [5, 0, 70, 130, 1]
    offsets, slots = make_routing(counts)
    I, K = 104, 192
    a = rand(slots, K, dtype=dtype, scale=0.3)
    w = rand(len(counts), 2 * I, K, dtype=dtype, scale=0.1)
    if not w_nk:
        w = w.transpose(1, 2).contiguous()
    out = mgg.grouped_gemm(a, w, offsets, config=cfg, w_nk=w_nk, epilogue="swiglu")
    full = ref_grouped(a, w, offsets, w_nk)
    ref = torch.nn.functional.silu(full[:, :I]) * full[:, I:]
    t = torch_grouped(a, w, offsets, w_nk).double()
    tref = torch.nn.functional.silu(t[:, :I]) * t[:, I:]
    assert out.shape == (slots, I)
    assert_close(out, ref, tref, f"swiglu cfg {cfg}")


def test_empty_and_capacity():
    # every expert empty, and a capacity larger than the routed rows
    offsets, slots = make_routing([0, 0, 0])
    a = rand(16, 64, dtype=torch.float16)
    w = rand(3, 64, 64, dtype=torch.float16)
    out = mgg.grouped_gemm(a, w, offsets, slots=16, config=2)
    assert out.shape == (16, 64)
    offsets, _ = make_routing([3, 0, 9])
    out = mgg.grouped_gemm(a, w, offsets, slots=16, config=2)
    ref = ref_grouped(a, w, offsets)
    assert_close(out[:12], ref, torch_grouped(a[:12], w, offsets), "capacity")


def test_schedule_reuse_and_errors():
    offsets, slots = make_routing([10, 20, 30])
    a = rand(slots, 64, dtype=torch.float16)
    w = rand(3, 64, 64, dtype=torch.float16)
    sched = mgg.make_schedule(offsets, mgg.config_desc(4)["bm"], slots)
    out = mgg.grouped_gemm(a, w, offsets, config=4, schedule=sched)
    assert_close(out, ref_grouped(a, w, offsets), torch_grouped(a, w, offsets))
    with pytest.raises(ValueError):
        mgg.grouped_gemm(a, w, offsets, config=0, schedule=sched)  # wrong BM
    with pytest.raises(RuntimeError):
        mgg.grouped_gemm(a[:, :60].contiguous(), w, offsets)  # K mismatch
    with pytest.raises(RuntimeError):
        mgg.grouped_gemm(a.float(), w, offsets)  # dtype


def test_checker_rejects_wrong_results():
    # The tolerance must not be vacuous: a wrong expert's weights or a dropped row must fail.
    torch.manual_seed(3)
    offsets, slots = make_routing([40, 50, 60])
    a = rand(slots, 64, dtype=torch.float16, scale=0.3)
    w = rand(3, 64, 64, dtype=torch.float16, scale=0.1)
    out = mgg.grouped_gemm(a, w, offsets, config=3)
    ref, t = ref_grouped(a, w, offsets), torch_grouped(a, w, offsets)
    assert_close(out, ref, t)
    wrong = out.clone()
    wrong[45] = out[5]
    with pytest.raises(AssertionError):
        assert_close(wrong, ref, t)
    swapped = mgg.grouped_gemm(a, w.flip(0), offsets, config=3)
    with pytest.raises(AssertionError):
        assert_close(swapped, ref, t)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and mgg._C.cublas_grouped_available()), reason="needs cuBLAS >= 12.5"
)
def test_cublas_grouped_baseline_agrees():
    # The benchmark baseline must itself be right, or the comparison means nothing.
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from bench.common import CublasGrouped

    torch.manual_seed(4)
    counts = [0, 17, 64, 5, 0, 130]
    offsets, slots = make_routing(counts)
    a = rand(slots, 128, dtype=torch.float16, scale=0.3)
    w = rand(len(counts), 96, 128, dtype=torch.float16, scale=0.1)
    out = torch.zeros(slots, 96, dtype=torch.float16, device="cuda")
    CublasGrouped(a, w, counts, out)()
    assert_close(out, ref_grouped(a, w, offsets), torch_grouped(a, w, offsets), "cublas grouped")


def test_autotune_picks_a_supported_config_and_caches():
    torch.manual_seed(5)
    mgg.clear_tuning()
    offsets, slots = make_routing([40, 0, 90, 130])
    a = rand(slots, 128, dtype=torch.float16, scale=0.3)
    w = rand(4, 96, 128, dtype=torch.float16, scale=0.1)
    cfg = mgg.autotune(a, w, offsets, iters=2)
    assert mgg.config_supported(cfg)
    assert mgg.autotune(a, w, offsets, iters=2) == cfg  # second call hits the cache
    out = mgg.grouped_gemm(a, w, offsets, config="tune")
    assert_close(out, ref_grouped(a, w, offsets), torch_grouped(a, w, offsets), "tuned")
    import json
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        path = f.name
    mgg.save_tuning(path)
    mgg.clear_tuning()
    mgg.load_tuning(path)
    assert mgg.autotune(a, w, offsets, iters=2) == cfg
    assert json.load(open(path))
    mgg.clear_tuning()


def test_debug_mode_rejects_bad_indices_and_offsets():
    offsets, slots = make_routing([10, 20])
    a = rand(slots, 64, dtype=torch.float16)
    w = rand(2, 64, 64, dtype=torch.float16)
    bad_rows = torch.arange(slots, device="cuda", dtype=torch.int32)
    bad_rows[3] = slots + 5
    mgg.set_debug(True)
    try:
        with pytest.raises(IndexError):
            mgg.grouped_gemm(a, w, offsets, a_rows=bad_rows, config=3)
        bad_off = torch.tensor([0, 25, 20], dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError):
            mgg.grouped_gemm(a, w, bad_off, slots=slots, config=3)
        mgg.grouped_gemm(a, w, offsets, config=3)  # valid input still runs
    finally:
        mgg.set_debug(False)


def test_out_of_contract_offsets_are_clamped_not_dereferenced():
    # Without debug checks, offsets past the token dimension must shrink the work, not read or write out of bounds.
    a = rand(32, 64, dtype=torch.float16)
    w = rand(2, 64, 64, dtype=torch.float16)
    offsets = torch.tensor([0, 20, 10_000], dtype=torch.int32, device="cuda")
    out = mgg.grouped_gemm(a, w, offsets, slots=32, config=3)
    torch.cuda.synchronize()
    assert out.shape == (32, 64)
    ref0 = a[:20].double() @ w[0].double().T
    assert (out[:20].double() - ref0).abs().max().item() < 5e-2
    ref1 = a[20:32].double() @ w[1].double().T  # expert 1 is clamped to the 12 rows that exist
    assert (out[20:32].double() - ref1).abs().max().item() < 5e-2


def test_swiglu_saturated_gates_stay_finite_and_correct():
    # Gates in the sigmoid's flat regions (exp overflows to inf below -88) must give 0 or the identity, not NaN.
    torch.manual_seed(6)
    offsets, slots = make_routing([64, 64])
    I, K = 64, 64
    a = rand(slots, K, dtype=torch.float16, scale=1.0)
    w = torch.zeros(2, 2 * I, K, dtype=torch.float16, device="cuda")
    w[:, :I, :] = (torch.randn(2, I, K, device="cuda") * 8.0).half()  # gate preactivations of order +-60..250
    w[:, I:, :] = (torch.randn(2, I, K, device="cuda") * 0.05).half()
    out = mgg.grouped_gemm(a, w, offsets, config=3, epilogue="swiglu")
    full = ref_grouped(a, w, offsets)
    ref = torch.nn.functional.silu(full[:, :I]) * full[:, I:]
    assert torch.isfinite(out).all()
    assert (out.double() - ref).abs().max().item() <= ref.abs().max().item() * 2.0**-8 + 1e-3
    assert full[:, :I].min().item() < -88  # the test really covers the exp-overflow range


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_kernels_work_on_every_device():
    # Dynamic shared memory above 48 KB must be enabled on each device, not just the first one that ran a kernel.
    torch.manual_seed(7)
    for dev in (0, 1, 0, 1):
        with torch.cuda.device(dev):
            offsets, slots = make_routing([100, 0, 300])
            a = rand(slots, 128, dtype=torch.float16, scale=0.3)
            w = rand(3, 96, 128, dtype=torch.float16, scale=0.1)
            out = mgg.grouped_gemm(a, w, offsets, config=0)
            assert_close(out, ref_grouped(a, w, offsets), torch_grouped(a, w, offsets), f"device {dev}")
