"""What each fusion is worth: the MoE forward with one fusion switched off at a time (same kernels,
extra launches and memory traffic where the fusion is removed)."""

import argparse

import torch

import mgg
from bench.common import MODELS, bench, gpu_name, write_csv
from bench.moe import make_ids
from mgg import _C, moe


def variants(x, ids, wts, w_up, w_down):
    E, two_i, H = w_up.shape
    I = two_i // 2

    def run(gather_fused=True, swiglu_fused=True, scatter_fused=True):
        r = moe.route(ids, E, wts)
        slots = r.slots
        cfg_up = mgg.select_config(slots, E, two_i, H, "swiglu" if swiglu_fused else "plain")
        cfg_dn = mgg.select_config(slots, E, H, I)
        s_up = mgg.Schedule(r.offsets, mgg.config_desc(cfg_up)["bm"], slots)
        s_dn = (
            s_up
            if mgg.config_desc(cfg_dn)["bm"] == s_up.bm
            else mgg.Schedule(r.offsets, mgg.config_desc(cfg_dn)["bm"], slots)
        )
        if gather_fused:
            src, a_rows = x, r.a_rows
        else:
            src, a_rows = x[r.a_rows.long()], None  # materialize the permuted tokens
        if swiglu_fused:
            h = mgg.grouped_gemm(
                src, w_up, r.offsets, a_rows=a_rows, slots=slots, config=cfg_up, epilogue="swiglu", schedule=s_up
            )
        else:
            gu = mgg.grouped_gemm(src, w_up, r.offsets, a_rows=a_rows, slots=slots, config=cfg_up, schedule=s_up)
            h = _C.swiglu_fwd(gu, None)
        if scatter_fused:
            out = mgg.grouped_gemm(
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
            return moe.combine(out, r.topk)
        out = mgg.grouped_gemm(
            h, w_down, r.offsets, row_scale=r.sorted_weights, slots=slots, config=cfg_dn, schedule=s_dn
        )
        unsorted = torch.empty_like(out)
        unsorted[r.order.long()] = out  # separate scatter pass
        return moe.combine(unsorted, r.topk)

    return {
        "all fusions": lambda: run(),
        "no gather fusion": lambda: run(gather_fused=False),
        "no SwiGLU fusion": lambda: run(swiglu_fused=False),
        "no scatter fusion": lambda: run(scatter_fused=False),
        "no fusions": lambda: run(False, False, False),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"])
    ap.add_argument("--models", default="olmoe-1b-7b,qwen3-30b-a3b,mixtral-8x7b")
    ap.add_argument("--tokens", default="16,256,2048,8192")
    ap.add_argument("--out", default="results/ablate.csv")
    args = ap.parse_args()
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    print(gpu_name())
    rows = []
    for name in args.models.split(","):
        m = MODELS[name]
        E, H, I, topk = m["E"], m["H"], m["I"], m["topk"]
        w_up = torch.empty(E, 2 * I, H, device="cuda", dtype=dtype)
        w_down = torch.empty(E, H, I, device="cuda", dtype=dtype)
        for g in range(E):
            w_up[g].normal_(0, 0.02)
            w_down[g].normal_(0, 0.02)
        for T in map(int, args.tokens.split(",")):
            x = torch.randn(T, H, device="cuda", dtype=dtype)
            ids = make_ids(T, topk, E, 0.0)
            wts = torch.softmax(torch.randn(T, topk, device="cuda"), dim=-1)
            base = None
            for vname, fn in variants(x, ids, wts, w_up, w_down).items():
                ms = bench(fn, warmup=5, iters=30, flush_l2=False)
                base = base or ms
                rows.append(dict(model=name, tokens=T, variant=vname, ms=ms, vs_full=ms / base))
                print(f"{name:18s} T={T:5d} {vname:18s} {ms:8.3f} ms  ({ms / base:.2f}x of full)", flush=True)
                write_csv(args.out, rows)
        w_up = w_down = None  # free before the next model


if __name__ == "__main__":
    main()
