#!/usr/bin/env python3
"""Table 5: iteration rules against the first-peak reference, for M <= N/4 and for all M < N.

    python iteration_rules_check.py      # standard library only; writes iteration_rules_check.csv
"""
import csv
import math
from pathlib import Path

SIZES = (8, 16, 32, 64, 128, 256)


def success(k, M, N):
    return math.sin((2 * k + 1) * math.asin(math.sqrt(M / N))) ** 2


def nearest(x):
    return math.floor(x + 0.5)


def first_peak(M, N):
    return max(0, nearest(math.pi / (4 * math.asin(math.sqrt(M / N))) - 0.5))


RULES = {
    "implemented_floor": lambda M, N: math.floor(math.pi / 4 * math.sqrt(N / M)),
    "printed_v1": lambda M, N: max(1, nearest(math.pi / 4 * math.sqrt(N / M))),
}
GRIDS = {"M<=N/4": lambda N: N // 4, "M<N": lambda N: N - 1}

rows = []
for grid, last in GRIDS.items():
    for rule, k in RULES.items():
        short = {N: [success(first_peak(M, N), M, N) - success(k(M, N), M, N)
                     for M in range(1, last(N) + 1)] for N in SIZES}
        short["all"] = [s for N in SIZES for s in short[N]]
        for N, s in short.items():
            rows.append(dict(grid=grid, rule=rule, N=N, cells=len(s), below=sum(x > 1e-9 for x in s),
                             mean_shortfall=round(sum(s) / len(s), 6)))
with open(Path(__file__).with_suffix(".csv"), "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
for r in rows:
    if r["N"] == "all":
        print(r)
