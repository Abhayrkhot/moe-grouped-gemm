"""Fit the static tile-configuration rule from a sweep (results/gemm_sweep2.csv).

Cases are bucketed by rows per expert (log2, half-steps). In each bucket the rule picks the configuration with the
best geometric-mean fraction of the per-case best throughput, so one odd shape cannot decide a bucket. Prints the
rule as Python and how close it gets to the per-case optimum, next to the previous rule.
"""

import argparse
import csv
import math
import re
from collections import defaultdict


def load(path):
    return list(csv.DictReader(open(path)))


def bucket(avg):
    return round(2 * math.log2(max(avg, 1.0)))


def fit(rows, suffix):
    pat = re.compile(rf"cfg(\d+){suffix}_tflops$")
    cases = []
    for r in rows:
        perf = {int(m.group(1)): float(v) for k, v in r.items() if v and (m := pat.match(k))}
        if perf:
            cases.append((int(r["slots"]) / int(r["E"]), perf, r))
    by_bucket = defaultdict(list)
    for avg, perf, r in cases:
        by_bucket[bucket(avg)].append((perf, r))
    rule = {}
    for b, items in sorted(by_bucket.items()):
        cfgs = set.intersection(*[set(p) for p, _ in items])
        best = max(cfgs, key=lambda c: sum(math.log(p[c] / max(p.values())) for p, _ in items))
        rule[b] = best
    return cases, rule


def evaluate(cases, rule, fallback):
    effs = []
    for avg, perf, _ in cases:
        cfg = rule.get(bucket(avg), fallback)
        effs.append(perf.get(cfg, min(perf.values())) / max(perf.values()))
    return sum(effs) / len(effs), min(effs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="results/gemm_sweep2.csv")
    args = ap.parse_args()
    rows = load(args.csv)
    for name, suffix in (("plain", ""), ("swiglu", "_swiglu")):
        cases, rule = fit(rows, suffix)
        if not cases:
            continue
        mean, worst = evaluate(cases, rule, 0)
        print(
            f"\n# {name}: {len(cases)} cases; the rule reaches {mean * 100:.1f}% of the per-case best on average, "
            f"worst case {worst * 100:.0f}%"
        )
        print(f"_RULE_{name.upper()} = {{  # round(2*log2(rows per expert)) -> config id")
        for b, c in rule.items():
            print(f"    {b}: {c},  # ~{2 ** (b / 2):.0f} rows/expert")
        print("}")


if __name__ == "__main__":
    main()
