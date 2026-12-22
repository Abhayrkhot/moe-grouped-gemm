"""Plain GEMM vs the fused SwiGLU epilogue at equal MMA work, per tile configuration and intermediate size.
Used to decide when the fused epilogue pays off (it saves the activation pass but must not slow the mainloop)."""

import argparse

import torch

import mgg
from bench.common import bench, offsets_from, tflops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", type=int, default=8)
    ap.add_argument("--H", type=int, default=4096)
    ap.add_argument("--I", default="14336,14344,14080")
    ap.add_argument("--rows", type=int, default=2048, help="rows per expert")
    ap.add_argument("--configs", default="0,1,2,3,8,10,16,17,18,19")
    args = ap.parse_args()
    print(torch.cuda.get_device_name(0))
    for I in map(int, args.I.split(",")):
        counts = [args.rows] * args.E
        slots = sum(counts)
        off = offsets_from(counts)
        a = torch.randn(slots, args.H, device="cuda", dtype=torch.float16) * 0.1
        w = torch.empty(args.E, 2 * I, args.H, device="cuda", dtype=torch.float16)
        for g in range(args.E):
            w[g].normal_(0, 0.05)
        flops = 2.0 * slots * 2 * I * args.H
        gu = mgg.grouped_gemm(a, w, off, slots=slots, config=2)
        act_ms = bench(lambda: mgg._C.swiglu_fwd(gu, None))
        for cfg in map(int, args.configs.split(",")):
            if not mgg.config_supported(cfg):
                continue
            sch = mgg.make_schedule(off, mgg.config_desc(cfg)["bm"], slots)
            p = bench(lambda: mgg.grouped_gemm(a, w, off, slots=slots, config=cfg, schedule=sch))
            f = bench(lambda: mgg.grouped_gemm(a, w, off, slots=slots, config=cfg, schedule=sch, epilogue="swiglu"))
            print(
                f"I={I:6d} cfg {cfg:2d} {mgg.config_desc(cfg)['bm']}x{mgg.config_desc(cfg)['bn']}x"
                f"{mgg.config_desc(cfg)['bk']}: plain {tflops(flops, p):6.1f} TFLOP/s ({p:7.3f} ms)  "
                f"fused {tflops(flops, f):6.1f} ({f:7.3f} ms)  plain+act {p + act_ms:7.3f} ms  "
                f"fused/(plain+act) = {f / (p + act_ms):.3f}",
                flush=True,
            )
        a = w = gu = None


if __name__ == "__main__":
    main()
