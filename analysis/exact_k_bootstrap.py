#!/usr/bin/env python3
"""Exact-k baseline and bootstrap confidence intervals for the paired comparisons.

Needs a raw_results.csv from a full run that includes the extra method
"standard_grover_exact" (standard Grover with k = round(pi/(4*theta) - 1/2)).

  python exact_k_bootstrap.py path/to/raw_results.csv

Writes exact_k_bootstrap.json next to this script and prints the tables.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

RAW = sys.argv[1]
B = 10000
PAIR_KEYS = ["dataset", "seed", "N", "query_id", "shots", "noise_level", "missingness"]
METHODS = ["standard_grover", "standard_grover_exact", "random_order_grover", "rarity_only_grover",
           "gate_cost_only_grover", "CARE-QSearch-oracle-M", "CARE-QSearch-adaptive", "CARE-Fuse", "CARE-Fuse-95"]

raw = pd.read_csv(RAW, low_memory=False)
q = raw[raw.method.isin(METHODS)].copy()
for c in ["success_probability", "oracle_depth", "CX_count", "total_resource_cost", "RAQC", "grover_iterations"]:
    q[c] = pd.to_numeric(q[c], errors="coerce")

# Per-method summary over all conditions (same layout as the ablation table).
summary = {}
for m in METHODS:
    g = q[q.method == m]
    summary[m] = dict(runs=len(g), success=g.success_probability.mean(), depth=g.oracle_depth.mean(),
                      cx=g.CX_count.mean(), total_cost=g.total_resource_cost.mean(),
                      median_raqc=g.RAQC.median(), mean_k=g.grover_iterations.mean())

rng = np.random.default_rng(20261204)


def boot_ci(d):
    d = np.asarray(d, dtype=float)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(treat, base):
    out = {}
    for metric in ["success_probability", "total_resource_cost", "RAQC"]:
        pv = q.pivot_table(index=PAIR_KEYS, columns="method", values=metric, aggfunc="mean")
        p = pv[[base, treat]].dropna()
        d = p[treat] - p[base]
        try:
            pval = float(stats.wilcoxon(p[treat], p[base]).pvalue) if not np.allclose(d, 0) else float("nan")
        except ValueError:
            pval = float("nan")
        lo, hi = boot_ci(d)
        out[metric] = dict(n_pairs=len(p), mean_diff=float(d.mean()), median_diff=float(d.median()),
                           ci95_low=lo, ci95_high=hi, wilcoxon_p=pval)
    return out


comparisons = {}
for base in ["standard_grover", "standard_grover_exact"]:
    for t in ["CARE-QSearch-adaptive", "CARE-Fuse", "CARE-Fuse-95", "CARE-QSearch-oracle-M"]:
        comparisons[f"{t} vs {base}"] = paired(t, base)
comparisons["standard_grover_exact vs standard_grover"] = paired("standard_grover_exact", "standard_grover")

# Fuse-95 retention against each reference, on realised success over matched pairs.
pv = q.pivot_table(index=PAIR_KEYS, columns="method", values="success_probability", aggfunc="mean")
retention = {base: float((pv["CARE-Fuse-95"] >= 0.95 * pv[base]).mean())
             for base in ["standard_grover", "standard_grover_exact"]}

res = dict(summary=summary, comparisons=comparisons, fuse95_retention=retention, bootstrap_resamples=B)
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "exact_k_bootstrap.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1, default=float)

pd.set_option("display.width", 200)
print(pd.DataFrame(summary).T.round(3))
for k, v in comparisons.items():
    print(k)
    print(pd.DataFrame(v).T.round(4))
print("Fuse-95 retention:", retention)
