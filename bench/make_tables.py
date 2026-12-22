"""Turns results/*.csv into results/RESULTS.md (markdown tables); the README quotes these numbers."""

import csv
import os
import statistics

R = "results"


def load(name):
    p = os.path.join(R, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def f(x, nd=1):
    return f"{float(x):.{nd}f}" if x not in (None, "") else "n/a"


def gemm_table(out):
    rows = load("gemm.csv")
    if not rows:
        return
    out.append("## Grouped GEMM, FP16, one A100-SXM4-80GB\n")
    out.append(
        "TFLOP/s of each expert GEMM of the layer (`up` = gate+up projection, `down`), routing balanced (skew 0) "
        "or Zipf-skewed (skew 1). `loop` = one `torch.mm` per expert; `cublasG` = `cublasGemmGroupedBatchedEx`; "
        "`dense` = one cuBLAS GEMM of the same total shape (the ceiling when all experts are the same size); "
        "`roofline` = min(312 TFLOP/s, HBM bandwidth) for the bytes the problem must move.\n"
    )
    out.append(
        "| model | tokens | skew | gemm | rows/expert | mgg | loop | torch gmm | cublasG | dense | vs loop | vs cublasG | % dense | % roofline |"
    )
    out.append("|:--|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for r in rows:
        avg = int(r["slots"]) / int(r["E"])
        cg = r.get("cublas_grouped_tflops")
        out.append(
            f"| {r['model']} | {r['tokens']} | {r['skew']} | {r['gemm']} | {avg:.0f} | {f(r['mgg_tflops'])} | "
            f"{f(r['loop_tflops'])} | {f(r.get('gmm_tflops'))} | {f(cg)} | {f(r['dense_tflops'])} | "
            f"{float(r['vs_loop']):.2f}x | {(float(r['mgg_tflops']) / float(cg)):.2f}x | "
            f"{float(r['vs_dense']) * 100:.0f}% | {float(r['vs_roofline']) * 100:.0f}% |"
            if cg
            else f"| {r['model']} | {r['tokens']} | {r['skew']} | {r['gemm']} | {avg:.0f} | {f(r['mgg_tflops'])} | "
            f"{f(r['loop_tflops'])} | {f(r.get('gmm_tflops'))} | n/a | {f(r['dense_tflops'])} | "
            f"{float(r['vs_loop']):.2f}x | n/a | {float(r['vs_dense']) * 100:.0f}% | {float(r['vs_roofline']) * 100:.0f}% |"
        )
    mg = [float(r["mgg_tflops"]) for r in rows]
    cgs = [float(r["mgg_tflops"]) / float(r["cublas_grouped_tflops"]) for r in rows if r.get("cublas_grouped_tflops")]
    vl = [float(r["vs_loop"]) for r in rows]
    out.append("")
    out.append(
        f"Summary over {len(rows)} cases: peak {max(mg):.0f} TFLOP/s; speedup over the per-expert loop "
        f"{min(vl):.2f}x to {max(vl):.2f}x (median {statistics.median(vl):.2f}x)"
        + (
            f"; over cuBLAS grouped {min(cgs):.2f}x to {max(cgs):.2f}x (median {statistics.median(cgs):.2f}x)"
            if cgs
            else ""
        )
        + ".\n"
    )


def moe_table(out):
    rows = load("moe.csv")
    if not rows:
        return
    out.append("## MoE block forward (route, up/gate + SwiGLU, down, combine), FP16\n")
    out.append(
        "Wall time per call. `eager` is the per-expert loop in PyTorch (what Hugging Face-style blocks do); "
        "`torch gmm` routes with torch ops and uses `torch._grouped_mm`; `graph` is the time of one CUDA-graph replay "
        "(eager cannot be captured: it reads the routing on the host). Kernels = CUDA kernels launched per forward. "
        "GB/s is the achieved HBM bandwidth on the bytes that must be read (weights of the experts that got a token).\n"
    )
    out.append(
        "| model | tokens | skew | eager ms (kernels) | torch gmm ms (kernels) | mgg ms (kernels) | mgg graph ms | vs eager | vs torch gmm | mgg GB/s | mgg TFLOP/s |"
    )
    out.append("|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for r in rows:
        out.append(
            f"| {r['model']} | {r['tokens']} | {r['skew']} | {f(r['eager_ms'], 3)} ({r['eager_kernels']}) | "
            f"{f(r.get('torch_gmm_ms'), 3)} ({r.get('torch_gmm_kernels', '')}) | {f(r['mgg_ms'], 3)} ({r['mgg_kernels']}) | "
            f"{f(r['mgg_graph_ms'], 3)} | {float(r['vs_eager']):.1f}x | {f(r.get('vs_torch_gmm'), 2)}x | "
            f"{f(r.get('mgg_gbs'), 0)} | {f(r['mgg_tflops'], 0)} |"
        )
    out.append("")


def ablate_table(out):
    rows = load("ablate.csv")
    if not rows:
        return
    out.append("## What each fusion is worth (forward time relative to all fusions on; >1 = the fusion helps)\n")
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    out.append("| model | tokens | " + " | ".join(variants) + " |")
    out.append("|:--|--:|" + "--:|" * len(variants))
    keys = list(dict.fromkeys((r["model"], r["tokens"]) for r in rows))
    for k in keys:
        cells = {r["variant"]: r for r in rows if (r["model"], r["tokens"]) == k}
        out.append(
            f"| {k[0]} | {k[1]} | "
            + " | ".join(f"{float(cells[v]['ms']):.3f} ms ({float(cells[v]['vs_full']):.2f}x)" for v in variants)
            + " |"
        )
    out.append("")


def train_table(out):
    rows = load("train.csv")
    if not rows:
        return
    out.append("## Training step (forward + backward), BF16\n")
    out.append("| model | tokens | eager ms | mgg ms | speedup | mgg TFLOP/s |")
    out.append("|:--|--:|--:|--:|--:|--:|")
    for r in rows:
        out.append(
            f"| {r['model']} | {r['tokens']} | {f(r['eager_ms'], 2)} | {f(r['mgg_ms'], 2)} | "
            f"{float(r['speedup']):.1f}x | {f(r['mgg_tflops'], 0)} |"
        )
    out.append("")


def main():
    out = ["# Results\n", "Generated by `python -m bench.make_tables` from the CSVs next to this file.\n"]
    for fn in (gemm_table, moe_table, ablate_table, train_table):
        fn(out)
    with open(os.path.join(R, "RESULTS.md"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
