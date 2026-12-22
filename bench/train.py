"""Training step (forward + backward) of the MoE block: mgg's differentiable block against the eager
per-expert loop, both under autograd."""

import argparse

import torch

from bench.common import MODELS, bench, gpu_name, write_csv
from bench.moe import eager_moe, make_ids
from mgg import moe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="bf16", choices=["fp16", "bf16"])
    ap.add_argument("--models", default="mixtral-8x7b,olmoe-1b-7b,deepseek-v2-lite,qwen3-30b-a3b")
    ap.add_argument("--tokens", default="2048,8192")
    ap.add_argument("--out", default="results/train.csv")
    args = ap.parse_args()
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    print(gpu_name(), "torch", torch.__version__)
    rows = []
    for name in args.models.split(","):
        m = MODELS[name]
        E, H, I, topk = m["E"], m["H"], m["I"], m["topk"]
        if E * 3 * I * H * 2 * 3 > 60e9:  # weights + gradients (+ loop temporaries) must fit
            continue
        torch.manual_seed(0)
        w_up = torch.empty(E, 2 * I, H, device="cuda", dtype=dtype)
        w_down = torch.empty(E, H, I, device="cuda", dtype=dtype)
        for g in range(E):
            w_up[g].normal_(0, 0.02)
            w_down[g].normal_(0, 0.02)
        w_up.requires_grad_()
        w_down.requires_grad_()
        for T in map(int, args.tokens.split(",")):
            x = torch.randn(T, H, device="cuda", dtype=dtype, requires_grad=True)
            ids = make_ids(T, topk, E, 0.0)
            wts = torch.softmax(torch.randn(T, topk, device="cuda"), dim=-1).requires_grad_()
            dy = torch.randn(T, H, device="cuda", dtype=dtype)

            def step(impl):
                def f():
                    for t in (x, wts, w_up, w_down):
                        t.grad = None
                    impl(x, ids, wts, w_up, w_down).backward(dy)

                return f

            flops = 18.0 * T * topk * H * I
            row = dict(model=name, tokens=T, E=E, topk=topk, dtype=args.dtype)
            row["eager_ms"] = bench(step(eager_moe), warmup=3, iters=10, flush_l2=False)
            row["mgg_ms"] = bench(step(moe.moe), warmup=3, iters=20, flush_l2=False)
            row["mgg_tflops"] = flops / (row["mgg_ms"] * 1e-3) / 1e12
            row["speedup"] = row["eager_ms"] / row["mgg_ms"]
            rows.append(row)
            print(
                f"{name:18s} T={T:5d} eager {row['eager_ms']:8.2f} ms | mgg {row['mgg_ms']:8.2f} ms "
                f"({row['mgg_tflops']:.0f} TFLOP/s) | x{row['speedup']:.2f}",
                flush=True,
            )
            write_csv(args.out, rows)
        w_up = w_down = None  # free before the next model


if __name__ == "__main__":
    main()
