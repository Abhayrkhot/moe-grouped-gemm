"""Grouped GEMM against its baselines on MoE shapes.

For each (model, tokens, routing skew) both expert GEMMs of the layer are timed:
  up    : [slots, H] x [H -> 2I]   (gate and up projections stacked)
  down  : [slots, I] x [I -> H]
Baselines: a Python loop of torch.mm per expert ("loop": what a naive MoE layer does, E launches
and a host-side sync on the counts) and, if this PyTorch has it, torch._grouped_mm. "dense" is
cuBLAS on one [slots, K] x [K, N] GEMM, the ceiling for a perfectly balanced routing.
"""
import argparse
import sys

import torch

import mgg
from bench.common import MODELS, bench, gpu_name, offsets_from, routing_counts, tflops, write_csv


def loop_mm(a, w, counts):
    out = torch.empty(a.shape[0], w.shape[1], dtype=a.dtype, device=a.device)
    s = 0
    for g, c in enumerate(counts):
        if c:
            torch.mm(a[s : s + c], w[g].T, out=out[s : s + c])
        s += c
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"])
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--tokens", default="2048,8192,32768")
    ap.add_argument("--skews", default="0,1.0")
    ap.add_argument("--out", default="results/gemm.csv")
    ap.add_argument("--configs", default="auto", help="'auto' or comma-separated config ids to sweep")
    args = ap.parse_args()
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    has_gmm = hasattr(torch, "_grouped_mm")
    rows = []
    print(gpu_name(), "torch", torch.__version__, "_grouped_mm" if has_gmm else "")
    for name in args.models.split(","):
        m = MODELS[name]
        E, H, I, topk = m["E"], m["H"], m["I"], m["topk"]
        for tokens in map(int, args.tokens.split(",")):
            for skew in map(float, args.skews.split(",")):
                counts = routing_counts(tokens, topk, E, skew)
                slots = sum(counts)
                offsets = offsets_from(counts)
                for gemm, (N, K) in {"up": (2 * I, H), "down": (H, I)}.items():
                    if E * N * K * 2 > 40e9:
                        continue
                    torch.manual_seed(0)
                    a = (torch.randn(slots, K, device="cuda") * 0.1).to(dtype)
                    w = (torch.randn(E, N, K, device="cuda") * 0.05).to(dtype)
                    flops = 2.0 * slots * N * K
                    row = dict(model=name, tokens=tokens, skew=skew, gemm=gemm, E=E, N=N, K=K, slots=slots,
                               max_count=max(counts), dtype=args.dtype)
                    row["loop_ms"] = bench(lambda: loop_mm(a, w, counts))
                    row["loop_tflops"] = tflops(flops, row["loop_ms"])
                    if has_gmm:
                        offs_i32 = offsets[1:].contiguous()
                        try:
                            row["gmm_ms"] = bench(lambda: torch._grouped_mm(a, w.transpose(1, 2), offs=offs_i32))
                            row["gmm_tflops"] = tflops(flops, row["gmm_ms"])
                        except Exception as e:  # not supported on this GPU / build
                            print("  torch._grouped_mm unavailable:", str(e)[:80], file=sys.stderr)
                            has_gmm = False
                    dense_a = a
                    dense_w = w[0]
                    row["dense_ms"] = bench(lambda: torch.mm(dense_a, dense_w.T))
                    row["dense_tflops"] = tflops(flops, row["dense_ms"])
                    cfgs = [mgg.select_config(slots, E, N, K)] if args.configs == "auto" else [int(c) for c in args.configs.split(",")]
                    best = None
                    for cfg in cfgs:
                        sched = mgg.make_schedule(offsets, mgg.config_desc(cfg)["bm"], slots)
                        ms = bench(lambda: mgg.grouped_gemm(a, w, offsets, config=cfg, schedule=sched))
                        if best is None or ms < best[1]:
                            best = (cfg, ms)
                    row["mgg_cfg"], row["mgg_ms"] = best
                    row["mgg_tflops"] = tflops(flops, best[1])
                    row["vs_loop"] = row["loop_ms"] / best[1]
                    row["vs_dense"] = row["mgg_tflops"] / row["dense_tflops"]
                    rows.append(row)
                    print(f"{name:18s} T={tokens:6d} skew={skew:3.1f} {gemm:4s} slots={slots:6d} "
                          f"loop {row['loop_tflops']:6.1f}  mgg {row['mgg_tflops']:6.1f}  dense {row['dense_tflops']:6.1f} TFLOP/s "
                          f"| x{row['vs_loop']:.2f} vs loop, {row['vs_dense']*100:.0f}% of dense (cfg {best[0]})", flush=True)
                    del a, w
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
