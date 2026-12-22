"""Timing helpers and the MoE workloads used by every benchmark."""

from __future__ import annotations

import csv
import os
import statistics
import subprocess

import torch

# name, experts, hidden, intermediate, top-k  (the shapes of real open MoE models)
MODELS = {
    "mixtral-8x7b": dict(E=8, H=4096, I=14336, topk=2),
    "olmoe-1b-7b": dict(E=64, H=2048, I=1024, topk=8),
    "deepseek-v2-lite": dict(E=64, H=2048, I=1408, topk=6),
    "qwen3-30b-a3b": dict(E=128, H=2048, I=768, topk=8),
    "deepseek-v3": dict(E=256, H=7168, I=2048, topk=8),
}


def routing_counts(num_tokens: int, topk: int, E: int, skew: float, seed: int = 0) -> list[int]:
    """Tokens per expert. skew=0 is balanced; larger skew follows a Zipf-like popularity
    (a few experts get most tokens), the usual shape of an untrained or specialised router."""
    g = torch.Generator().manual_seed(seed)
    total = num_tokens * topk
    if skew == 0:
        base = total // E
        counts = [base] * E
        for i in range(total - base * E):
            counts[i] += 1
        return counts
    p = 1.0 / torch.arange(1, E + 1, dtype=torch.float64) ** skew
    p = p[torch.randperm(E, generator=g)]
    p /= p.sum()
    counts = torch.multinomial(p.float(), total, replacement=True, generator=g).bincount(minlength=E)
    # a token picks distinct experts, so no expert can hold more than num_tokens rows
    cap = num_tokens
    counts = counts.clamp(max=cap)
    return counts.tolist()


def offsets_from(counts, device="cuda"):
    off = torch.zeros(len(counts) + 1, dtype=torch.int32)
    off[1:] = torch.cumsum(torch.tensor(counts, dtype=torch.int64), 0).to(torch.int32)
    return off.to(device)


_flush = None


def bench(fn, *, warmup=10, iters=50, flush_l2=True) -> float:
    """Median milliseconds per call, timed with CUDA events, L2 flushed before each call."""
    global _flush
    if _flush is None:
        _flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        if flush_l2:
            _flush.zero_()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


def tflops(flops: float, ms: float) -> float:
    return flops / (ms * 1e-3) / 1e12


def gpu_name() -> str:
    return torch.cuda.get_device_name(0)


def git_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def write_csv(path: str, rows: list[dict]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def roofline_tflops(counts, N, K, elem_bytes=2, peak_tflops=312.0, hbm_gbs=2039.0) -> float:
    """Attainable TFLOP/s of the grouped GEMM on an A100: min(compute peak, bandwidth bound).
    Bytes moved at the minimum: the weights of every expert that has tokens, A once, C once."""
    slots = sum(counts)
    active = sum(1 for c in counts if c)
    byts = elem_bytes * (active * N * K + slots * K + slots * N)
    t = max(2.0 * slots * N * K / (peak_tflops * 1e12), byts / (hbm_gbs * 1e9))
    return 2.0 * slots * N * K / t / 1e12


class CublasGrouped:
    """cuBLAS grouped-batched GEMM baseline (host-side counts, pointer arrays prepared once)."""

    def __init__(self, a, w, counts, out):
        from mgg import _C

        self.counts, self.N, self.K, self.C = [int(c) for c in counts], w.shape[1], w.shape[2], _C
        eb = a.element_size()
        rows = []
        start = 0
        for g, c in enumerate(self.counts):
            if c:
                rows.append(
                    (
                        a.data_ptr() + start * self.K * eb,
                        w.data_ptr() + g * self.N * self.K * eb,
                        out.data_ptr() + start * self.N * eb,
                    )
                )
            start += c
        self.ptrs = torch.tensor(rows, dtype=torch.int64, device=a.device).T.contiguous() if rows else None

    def __call__(self):
        if self.ptrs is not None:
            self.C.cublas_grouped(self.counts, self.N, self.K, self.ptrs)
