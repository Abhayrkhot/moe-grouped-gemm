"""Whole MoE feed-forward block: mgg against an eager PyTorch implementation and one built on
torch._grouped_mm (PyTorch's own grouped GEMM). Prefill-size and decode-size token counts,
each also replayed from a CUDA graph (the setting where launch count and host syncs matter)."""

import argparse

import torch

from bench.common import MODELS, bench, gpu_name, write_csv
from mgg import moe


def make_ids(T, topk, E, skew, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    p = torch.ones(E, device="cuda") if skew == 0 else 1.0 / torch.arange(1, E + 1, device="cuda").float() ** skew
    return (torch.rand(T, E, device="cuda", generator=g) * p).topk(topk, dim=1).indices.to(torch.int32)


def eager_moe(x, ids, wts, w_up, w_down):
    """Per-expert loop, the structure of Hugging Face MoE blocks (host sync on every expert's token list)."""
    return moe.moe_reference(x, ids, wts, w_up, w_down, dtype=x.dtype)


def torch_gmm_moe(x, ids, wts, w_up, w_down):
    E, two_i, _ = w_up.shape
    I, topk = two_i // 2, ids.shape[1]
    flat = ids.flatten()
    order = torch.argsort(flat, stable=True)
    # scatter_add instead of bincount: bincount reads its maximum on the host, which cannot be captured in a graph
    counts = torch.zeros(E, dtype=torch.int32, device=flat.device).scatter_add_(
        0, flat.long(), torch.ones_like(flat, dtype=torch.int32)
    )
    offs = counts.cumsum(0).to(torch.int32)
    tok = order // topk
    gu = torch._grouped_mm(x[tok], w_up.transpose(1, 2), offs=offs)
    h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
    o = torch._grouped_mm(h, w_down.transpose(1, 2), offs=offs) * wts.flatten()[order, None].to(x.dtype)
    return torch.zeros_like(x).index_add_(0, tok, o)


def count_kernels(fn) -> int:
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)


def graph_time(fn, ids, new_ids_fn):
    """Median ms of one replay; the routing inputs live in static buffers."""
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return bench(g.replay, flush_l2=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"])
    ap.add_argument("--models", default="mixtral-8x7b,olmoe-1b-7b,deepseek-v2-lite,qwen3-30b-a3b")
    ap.add_argument("--tokens", default="1,16,64,256,2048,8192")
    ap.add_argument("--skews", default="0,1.0")
    ap.add_argument("--out", default="results/moe.csv")
    args = ap.parse_args()
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    has_gmm = hasattr(torch, "_grouped_mm")
    print(gpu_name(), "torch", torch.__version__)
    rows = []
    for name in args.models.split(","):
        m = MODELS[name]
        E, H, I, topk = m["E"], m["H"], m["I"], m["topk"]
        torch.manual_seed(0)
        w_up = torch.empty(E, 2 * I, H, device="cuda", dtype=dtype)
        w_down = torch.empty(E, H, I, device="cuda", dtype=dtype)
        for g in range(E):
            w_up[g].normal_(0, 0.02)
            w_down[g].normal_(0, 0.02)
        for T in map(int, args.tokens.split(",")):
            for skew in map(float, args.skews.split(",")):
                x = torch.randn(T, H, device="cuda", dtype=dtype)
                ids = make_ids(T, topk, E, skew)
                wts = torch.softmax(torch.randn(T, topk, device="cuda"), dim=-1)
                flops = 6.0 * T * topk * H * I  # up+gate (2x) and down GEMMs, 2 flops per MAC
                fns = {
                    "eager": lambda: eager_moe(x, ids, wts, w_up, w_down),
                    "mgg": lambda: moe.moe_forward(x, ids, wts, w_up, w_down),
                }
                if has_gmm:
                    fns["torch_gmm"] = lambda: torch_gmm_moe(x, ids, wts, w_up, w_down)
                row = dict(model=name, tokens=T, skew=skew, E=E, topk=topk, dtype=args.dtype)
                for k, fn in fns.items():
                    row[f"{k}_ms"] = bench(fn, warmup=5, iters=30, flush_l2=False)
                    if k != "eager":  # eager syncs the host, so it cannot be captured
                        try:
                            row[f"{k}_graph_ms"] = graph_time(fn, ids, None)
                        except RuntimeError as e:  # e.g. torch._grouped_mm reads the offsets on the host on sm_80
                            print(f"  {k}: not capturable in a CUDA graph ({str(e)[:60]}...)")
                    row[f"{k}_kernels"] = count_kernels(fn)
                row["mgg_tflops"] = flops / (row["mgg_ms"] * 1e-3) / 1e12
                # Decode-size batches are memory bound: the weights of every expert that received a token
                # must be read once. Report the achieved HBM bandwidth against the A100's 2039 GB/s.
                active = int(torch.unique(ids).numel())
                eb = x.element_size()
                moved = active * 3 * I * H * eb + (T * H + T * topk * (2 * I + I + H) + T * H) * eb
                row["active_experts"] = active
                row["mgg_gbs"] = moved / (row["mgg_ms"] * 1e-3) / 1e9
                row["mgg_graph_gbs"] = moved / (row["mgg_graph_ms"] * 1e-3) / 1e9
                row["gmm_graph_capturable"] = int("torch_gmm_graph_ms" in row)
                row["vs_eager"] = row["eager_ms"] / row["mgg_ms"]
                if has_gmm:
                    row["vs_torch_gmm"] = row["torch_gmm_ms"] / row["mgg_ms"]
                    if "torch_gmm_graph_ms" in row:
                        row["vs_torch_gmm_graph"] = row["torch_gmm_graph_ms"] / row["mgg_graph_ms"]
                rows.append(row)
                print(
                    f"{name:18s} T={T:5d} skew={skew:3.1f} "
                    f"eager {row['eager_ms']:8.3f} ms ({row['eager_kernels']} kernels) | "
                    f"torch_gmm {row.get('torch_gmm_ms', float('nan')):7.3f} ({row.get('torch_gmm_kernels', 0)}) | "
                    f"mgg {row['mgg_ms']:7.3f} ({row['mgg_kernels']}) graph {row['mgg_graph_ms']:7.3f} | "
                    f"x{row['vs_eager']:.1f} vs eager, x{row.get('vs_torch_gmm', float('nan')):.2f} vs torch_gmm",
                    flush=True,
                )
                write_csv(args.out, rows)
        w_up = w_down = None  # free before the next model


if __name__ == "__main__":
    main()
