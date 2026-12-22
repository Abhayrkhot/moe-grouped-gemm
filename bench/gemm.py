"""Grouped GEMM against its baselines on MoE shapes.

For each (model, tokens, routing skew) both expert GEMMs of the layer are timed:
  up    : [slots, H] x [H -> 2I]   (gate and up projections stacked)
  down  : [slots, I] x [I -> H]
Baselines:
  loop     a Python loop of torch.mm per expert (what a naive MoE layer does: E launches and a host sync on the counts)
  gmm      torch._grouped_mm (PyTorch's grouped GEMM)
  cublasG  cublasGemmGroupedBatchedEx (the vendor grouped GEMM, cuBLAS >= 12.5)
  dense    cuBLAS on one [slots, K] x [K, N] GEMM, the ceiling for a perfectly balanced routing
roofline is min(compute peak, HBM bandwidth) for the bytes the problem must move.
"""

import argparse
import sys

import torch

import mgg
from bench.common import (
    MODELS,
    CublasGrouped,
    bench,
    gpu_name,
    offsets_from,
    roofline_tflops,
    routing_counts,
    tflops,
    write_csv,
)


def loop_mm(a, w, counts):
    out = torch.empty(a.shape[0], w.shape[1], dtype=a.dtype, device=a.device)
    s = 0
    for g, c in enumerate(counts):
        if c:
            torch.mm(a[s : s + c], w[g].T, out=out[s : s + c])
        s += c
    return out


def time_baselines(row, a, w, counts, offsets, flops, dtype_name, state):
    row["loop_ms"] = bench(lambda: loop_mm(a, w, counts))
    row["loop_tflops"] = tflops(flops, row["loop_ms"])
    if state["gmm"]:
        offs_i32 = offsets[1:].contiguous()
        try:
            row["gmm_ms"] = bench(lambda: torch._grouped_mm(a, w.transpose(1, 2), offs=offs_i32))
            row["gmm_tflops"] = tflops(flops, row["gmm_ms"])
        except Exception as e:  # not supported on this GPU / build
            print("  torch._grouped_mm unavailable:", str(e)[:80], file=sys.stderr)
            state["gmm"] = False
    if dtype_name == "fp16" and mgg._C.cublas_grouped_available():
        cout = torch.empty(a.shape[0], w.shape[1], dtype=a.dtype, device="cuda")
        try:
            row["cublas_grouped_ms"] = bench(CublasGrouped(a, w, counts, cout))
            row["cublas_grouped_tflops"] = tflops(flops, row["cublas_grouped_ms"])
        except Exception as e:
            print("  cublas grouped unavailable:", str(e)[:100], file=sys.stderr)
    dense_w = w[0]
    row["dense_ms"] = bench(lambda: torch.mm(a, dense_w.T))
    row["dense_tflops"] = tflops(flops, row["dense_ms"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"])
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--tokens", default="2048,8192,32768")
    ap.add_argument("--skews", default="0,1.0")
    ap.add_argument("--out", default="results/gemm.csv")
    ap.add_argument("--configs", default="auto", help="'auto' or comma-separated config ids to sweep")
    ap.add_argument("--no-baselines", action="store_true", help="time only mgg (for tile-configuration sweeps)")
    args = ap.parse_args()
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    state = {"gmm": hasattr(torch, "_grouped_mm")}
    rows = []
    print(gpu_name(), "torch", torch.__version__)
    nan = float("nan")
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
                    a = torch.randn(slots, K, device="cuda", dtype=dtype) * 0.1
                    w = torch.empty(E, N, K, device="cuda", dtype=dtype)
                    for g in range(E):  # one expert at a time: no FP32 copy of all the weights
                        w[g].normal_(0, 0.05)
                    flops = 2.0 * slots * N * K
                    row = dict(model=name, tokens=tokens, skew=skew, gemm=gemm, E=E, N=N, K=K, slots=slots)
                    row.update(max_count=max(counts), dtype=args.dtype)
                    if not args.no_baselines:
                        time_baselines(row, a, w, counts, offsets, flops, args.dtype, state)
                    if args.configs == "auto":
                        cfgs = [mgg.select_config(slots, E, N, K)]
                    else:
                        cfgs = [int(c) for c in args.configs.split(",") if mgg.config_supported(int(c))]
                    best = None
                    for cfg in cfgs:
                        sched = mgg.make_schedule(offsets, mgg.config_desc(cfg)["bm"], slots)
                        ms = bench(lambda: mgg.grouped_gemm(a, w, offsets, config=cfg, schedule=sched))
                        row[f"cfg{cfg}_tflops"] = tflops(flops, ms)
                        if args.configs != "auto" and gemm == "up":
                            # same MMA work with the fused SwiGLU epilogue (output is half as wide)
                            ms_f = bench(
                                lambda: mgg.grouped_gemm(a, w, offsets, config=cfg, schedule=sched, epilogue="swiglu")
                            )
                            row[f"cfg{cfg}_swiglu_tflops"] = tflops(flops, ms_f)
                        if best is None or ms < best[1]:
                            best = (cfg, ms)
                    row["mgg_cfg"], row["mgg_ms"] = best
                    row["mgg_tflops"] = tflops(flops, best[1])
                    row["roofline_tflops"] = roofline_tflops(counts, N, K)
                    row["vs_roofline"] = row["mgg_tflops"] / row["roofline_tflops"]
                    summary = f"mgg {row['mgg_tflops']:6.1f}"
                    if not args.no_baselines:
                        row["vs_loop"] = row["loop_ms"] / best[1]
                        row["vs_dense"] = row["mgg_tflops"] / row["dense_tflops"]
                        summary += (
                            f"  loop {row['loop_tflops']:6.1f}  gmm {row.get('gmm_tflops', nan):6.1f}"
                            f"  cublasG {row.get('cublas_grouped_tflops', nan):6.1f}  dense {row['dense_tflops']:6.1f}"
                            f" | x{row['vs_loop']:.2f} vs loop, {row['vs_dense'] * 100:.0f}% of dense,"
                        )
                    print(
                        f"{name:18s} T={tokens:6d} skew={skew:3.1f} {gemm:4s} slots={slots:6d} | TFLOP/s: {summary}"
                        f" {row['vs_roofline'] * 100:.0f}% of roofline (cfg {best[0]})",
                        flush=True,
                    )
                    rows.append(row)
                    write_csv(args.out, rows)
                    a = w = None  # free before the next allocation


if __name__ == "__main__":
    main()
