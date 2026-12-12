#!/usr/bin/env python3
"""Grover iteration policies when the oracle is the compiled-bitmap circuit (model B).

Every benchmark cell (480 cells, analysis/results/cell_costs.csv) is searched with
the compiled bitmap oracle of src/circuits.py, so loading the data is part of
every oracle call and the oracle cost grows with N.  Per Grover iteration

    CX_it = B_oracle_cx + B_diff_cx,  oneq_it = B_oracle_oneq + B_diff_oneq,
    depth_it = B_oracle_depth + B_diff_depth,  C_it = oneq_it + 10 CX_it,

and a run with k iterations costs C_total(k) = k C_it + 2n (n Hadamards and n
measurements), CX_run = k CX_it and depth_run = k depth_it + 2 (serial
composition plus the Hadamard and measurement layers).  Definitions follow the
shared v3 specification.

1. Policies, planned in two information regimes (oracle: the true M;
   independence: M_hat = clip(round(N prod_j s_j), 1, N - 1)) and always
   evaluated at the true M:
     standard      k_std = floor(pi/4 sqrt(N/M))
     exact         k_opt = round(pi/(4 theta) - 1/2)
     fuse          argmin C_total(k)/P_k subject to P_k >= 1/2 (noiseless plan)
     fuse95        min C_total(k) subject to P_k >= 0.95 P_{k_std}
     bbht          bounds of src.metrics.bbht_schedule (up to 8 rounds, k_r uniform
                   in {0..u_r - 1}), stopping at the first verified hit and
                   restarting after a failed pass; exact expectation over the
                   random iteration counts (does not use M)
     noiseaware    k minimising ECS(k) = C_total(k)/P(k) under the known lambda
     noiseaware_q  k minimising (k + 1)/P(k): the same with oracle queries as the
                   cost unit (k oracle calls plus one classical record check)
     k0            k = 0: measure the uniform superposition (one random record)
2. Noise: 'ideal' (p2 = 0, no readout error) and the sweep p2 in {0, 1e-6, 1e-5,
   1e-4, 1e-3, 1e-2}, p1 = p2/10, readout error 0.01 per index qubit:
     lambda = (1 - p2)^CX_it (1 - p1)^oneq_it,
     P(k) = (1 - pro)^n [lambda^k P_k + (1 - lambda^k) M/N] + (1 - (1 - pro)^n) M/N.
   Metrics: realised success P, ECS, expected queries to the first verified hit
   (ECS_q), CX and depth per run, expected CX to the first verified hit (ECX).
3. Break-even, per cell at the true M: the largest p2 at which a policy keeps 90%
   of its success at p2 = 0 (readout fixed at 0.01; solved exactly), and the p2
   above which iterations stop helping (k = 0 minimises the expected cost to the
   first verified hit), in weighted gate cost and in queries.
4. Heuristic check: signed relative error (heuristic - compiled)/compiled of the
   first-submission cost model (src.oracle.estimate_oracle_resources with order
   factor 1) against compiled model A, model B and the marked-set oracle.
5. Scaling: synthetic bitmaps for the 10 multi-predicate queries at N = 512, 1024,
   2048, 4096 (N records drawn with replacement from the full dataset, one seed
   each).  Oracle cost from a compositional count: per predicate block, the number
   of multi-controlled X gates times the compiled cost of one n-control MCX with
   the synthesis the transpiler uses in that block's ancilla context (clean or
   dirty idle flag qubits), plus the X layers and the flag marking.  Validated
   against full compilation (all 480 benchmark cells, N = 8..256, and the
   synthetic oracles at N = 512).  Fit CX ~ a N + b.
6. Cohort retrieval: expected oracle calls, classical checks and compiled CX to
   retrieve all M matches by repeated search with removal of found records (a
   removed record is false for every predicate and the oracle is recompiled; known
   remaining count), versus one classical scan of N records.
Statistics: query-level cluster bootstrap (16 (dataset, query) clusters, B = 10000,
numpy default_rng(20261208), percentile 95% intervals).  Ratios are summarised by
geometric means; success by arithmetic means.

Usage (repository root):
  python analysis/compiled_policy_study.py [--quick] [--out-dir DIR] [--boot B]
                                           [--cell-costs CSV] [--recompile]
                                           [--skip-full-compile]
Inputs: analysis/results/cell_costs.csv (compiled per-cell costs; if absent, the
needed cells are compiled here with src/circuits.py) and the two data files.
Outputs, all in --out-dir (default analysis/results):
  policy_cells.csv.gz            one row per cell x regime x noise setting x policy
  policy_table.csv               policy summaries with bootstrap CIs (all settings)
  policy_by_N.csv                the same per N
  policy_strata.csv              stratified by K and by M/N < 1/4
  policy_breakeven_cells.csv     per-cell break-even p2 values
  policy_breakeven_by_N.csv      break-even summary per N (benchmark and synthetic)
  policy_heuristic_cells.csv     heuristic versus compiled oracle cost per cell
  policy_heuristic_by_N.csv      signed relative errors per N with CIs
  policy_heuristic_by_query.csv  per (dataset, query, N), averaged over seeds
  policy_mcx_context.csv         compiled cost of one MCX per ancilla context
  policy_scaling_validation.csv  compositional versus full compilation
  policy_scaling_fullcompile.csv full compilations of the synthetic N = 512 oracles
                                 (cache, reused unless --recompile)
  policy_scaling_synthetic.csv   synthetic bitmaps N = 512..4096 per query
  policy_cohort_cells.csv        cohort retrieval per cell
  policy_summary.json            every number quoted
  policy_fig_noisy_success.png/.pdf, policy_fig_breakeven.png/.pdf,
  policy_fig_oracle_cx.png/.pdf
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ALPHA = 10.0
SEED = 20261208
READOUT = 0.01
P2_SWEEP = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
BENCH_LEVELS = (("low", 1e-5), ("medium", 1e-4), ("high", 1e-3))
REGIMES = ("oracle", "independence")
FIXED_K = ("standard", "exact", "fuse", "fuse95")
POLICIES = FIXED_K + ("bbht", "noiseaware", "noiseaware_q", "k0")
LABEL = {
    "standard": "Standard (k_std)", "exact": "Exact (k_opt)", "fuse": "Fuse", "fuse95": "Fuse-95",
    "bbht": "BBHT, early stop (pass)", "noiseaware": "Noise-aware (gate cost)",
    "noiseaware_q": "Noise-aware (queries)", "k0": "k = 0 (sample)",
}
METRICS = ("k", "P", "P_ideal_k", "ECS", "ECS_q", "runs", "CX_run", "depth_run", "depth_max", "ECX")
SYNTH_NS = {False: (512, 1024, 2048, 4096), True: (512, 1024)}
FULLCOMPILE_NS = {False: (512,), True: (64,)}
FIG_NS = {False: (32, 256), True: (16, 32)}
COHORT_P2 = 1e-4
RETAIN = 0.90
DATASET_CODE = {"cleveland": 0, "statlog": 1}
# Okabe-Ito hues (validated as a categorical set; secondary encoding by marker).
COLORS = {"standard": "#0072B2", "exact": "#D55E00", "fuse": "#009E73", "fuse95": "#E69F00",
          "bbht": "#CC79A7", "noiseaware_q": "#56B4E9", "k0": "#666666"}
MARKERS = {"standard": "o", "exact": "s", "fuse": "^", "fuse95": "D", "bbht": "v", "noiseaware_q": "P", "k0": "x"}


def p2_label(p: float) -> str:
    return "0" if p == 0 else f"1e{int(round(math.log10(p)))}"


SETTINGS = [("ideal", 0.0, 0.0)] + [(f"p2={p2_label(p)}", p, READOUT) for p in P2_SWEEP]
SWEEP_LABELS = [s for s, _, _ in SETTINGS[1:]]


def log(msg: str) -> None:
    print(f"[policy {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Grover success, iteration rules and the noise model
# ---------------------------------------------------------------------------

def grover_p(k, M, N):
    th = np.arcsin(np.sqrt(np.asarray(M, dtype=float) / N))
    return np.sin((2.0 * np.asarray(k, dtype=float) + 1.0) * th) ** 2


def k_std(M: int, N: int) -> int:
    return int(math.floor(math.pi / 4.0 * math.sqrt(N / M)))


def k_opt(M: int, N: int) -> int:
    th = math.asin(math.sqrt(M / N))
    return max(0, int(round(math.pi / (4.0 * th) - 0.5)))


def k_cap(N: int) -> int:
    """Largest iteration count any planner considers (past the first revival for M = 1)."""
    return int(math.ceil(math.pi / 2.0 * math.sqrt(N))) + 1


def log_survival(p2, cx, oneq):
    """ln lambda = CX ln(1 - p2) + oneq ln(1 - p2/10)."""
    p2 = np.asarray(p2, dtype=float)
    return cx * np.log1p(-p2) + oneq * np.log1p(-p2 / 10.0)


def survival(p2: float, cx: float, oneq: float) -> float:
    return float(np.exp(log_survival(p2, cx, oneq)))


def realised(p_ideal, ks, f, lam, r):
    """P = r [lam^k P_k + (1 - lam^k) f] + (1 - r) f = r lam^k (P_k - f) + f."""
    return r * np.power(lam, np.asarray(ks, dtype=float)) * (p_ideal - f) + f


def bbht_bounds(N: int, growth: float = 1.2, max_rounds: int = 8) -> list[int]:
    """Bounds u_r of src.metrics.bbht_schedule: round r draws k uniformly from {0..u_r - 1}."""
    max_m = max(1, int(math.ceil(math.sqrt(N))))
    m = 1
    ups: list[int] = []
    for _ in range(max_rounds):
        upper = max(1, min(max_m, int(math.ceil(m))))
        ups.append(upper)
        if upper >= max_m:
            break
        m = min(max_m, math.ceil(growth * upper))
    return ups


def clip_round(x: float, N: int) -> int:
    return int(min(N - 1, max(1, round(float(x)))))


# ---------------------------------------------------------------------------
# Input: compiled per-cell costs
# ---------------------------------------------------------------------------

def parse_conditions(labels: str):
    from src.query_generator import Condition

    out = []
    for part in str(labels).split(" | "):
        feature, op, value = part.strip().split(" ")
        out.append(Condition(feature, op, float(value)))
    return out


def compile_cell_costs(cells: list[dict]) -> pd.DataFrame:
    """Columns of analysis/cell_costs.csv that this study needs (used only if the table is absent)."""
    from src import circuits as C
    from src.query_generator import evaluate_condition

    rows = []
    for cell in cells:
        sub, conds, N = cell["sub"], cell["conditions"], cell["N"]
        n = int(round(math.log2(N)))
        K = len(conds)
        truths = [set(map(int, sub.index[evaluate_condition(sub, c).to_numpy(dtype=bool)])) for c in conds]
        t = [len(x) for x in truths]
        row = {k: cell[k] for k in ("dataset", "query_id", "K", "seed", "N", "M", "M_full", "N_full")}
        row.update(n=n, labels=" | ".join(c.label() for c in conds), true_counts="|".join(map(str, t)),
                   prevalences="|".join(f"{x / N:.6f}" for x in t), M_independence=N * math.prod(x / N for x in t),
                   marked="|".join(str(i) for i in sorted(cell["marked"])))
        for prefix, c in (("B_oracle", C.count_ops(C.bitmap_oracle(N, truths))), ("B_diff", C.diffusion_counts(n, idle=K)),
                          ("B_mark", C.mark_flags_counts(K, idle=n)),
                          ("B_markedset", C.count_ops(C.marked_set_oracle(N, cell["marked"], K=K))),
                          ("A_oracle", C.attribute_oracle_counts(conds))):
            for key in ("cx", "depth", "oneq"):
                row[f"{prefix}_{key}"] = c[key]
        rows.append(row)
        log(f"compiled {row['dataset']} {row['query_id']} seed {row['seed']} N {N}")
    return pd.DataFrame(rows)


def load_cells(path: Path, quick: bool) -> tuple[pd.DataFrame, str]:
    def keep(df: pd.DataFrame) -> pd.DataFrame:
        return df[(df["N"] <= 32) & (df["seed"] == 11)] if quick else df

    if path.exists():
        df = keep(pd.read_csv(path))
        source = str(path)
    else:
        from src.cells import iter_cells

        log(f"{path} not found: compiling the needed cells with src/circuits.py")
        wanted = [c for c in iter_cells() if (not quick) or (c["N"] <= 32 and c["seed"] == 11)]
        df = compile_cell_costs(wanted)
        source = "compiled here (cell_costs.csv absent)"
    df = df.sort_values(["dataset", "query_id", "seed", "N"]).reset_index(drop=True)
    df["n"] = np.round(np.log2(df["N"])).astype(int)
    df["cluster"] = df["dataset"] + "|" + df["query_id"]
    df["f"] = df["M"] / df["N"]
    df["M_hat"] = [clip_round(x, N) for x, N in zip(df["M_independence"], df["N"])]
    df["CX_it"] = df["B_oracle_cx"] + df["B_diff_cx"]
    df["oneq_it"] = df["B_oracle_oneq"] + df["B_diff_oneq"]
    df["depth_it"] = df["B_oracle_depth"] + df["B_diff_depth"]
    df["C_it"] = df["oneq_it"] + ALPHA * df["CX_it"]
    df["stratum_MN"] = np.where(df["f"] < 0.25, "M/N<1/4", "M/N>=1/4")
    return df, source


def load_truths(cells: pd.DataFrame) -> dict | None:
    """Per-predicate truth sets of each cell (needed only for X-layer counts)."""
    try:
        from src.cells import iter_cells
        from src.query_generator import evaluate_condition
    except Exception as exc:  # the benchmark modules may be mid-edit; X layers are then skipped
        log(f"truth sets unavailable ({exc!r}); compositional oneq/depth skipped for benchmark cells")
        return None
    want = set(zip(cells["dataset"], cells["query_id"], cells["seed"], cells["N"]))
    out = {}
    for cell in iter_cells():
        key = (cell["dataset"], cell["query_id"], cell["seed"], cell["N"])
        if key in want:
            sub = cell["sub"]
            out[key] = [set(map(int, sub.index[evaluate_condition(sub, c).to_numpy(dtype=bool)])) for c in cell["conditions"]]
    return out


# ---------------------------------------------------------------------------
# Query-level cluster bootstrap
# ---------------------------------------------------------------------------

class ClusterBootstrap:
    """Resample (dataset, query) clusters with replacement; statistics are pooled means
    with every cell of a drawn cluster entering with the cluster's multiplicity."""

    def __init__(self, clusters, B: int, seed: int = SEED):
        self.labels, self.codes = np.unique(np.asarray(clusters), return_inverse=True)
        self.C = len(self.labels)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, self.C, size=(B, self.C))
        flat = (draws + np.arange(B)[:, None] * self.C).ravel()
        self.W = np.bincount(flat, minlength=B * self.C).reshape(B, self.C).astype(float)

    def _sums(self, values, mask):
        v = np.asarray(values, dtype=float)
        ok = np.isfinite(v)
        if mask is not None:
            ok &= np.asarray(mask, dtype=bool)
        S = np.bincount(self.codes[ok], weights=v[ok], minlength=self.C)
        n = np.bincount(self.codes[ok], minlength=self.C).astype(float)
        return S, n

    def replicates(self, values, mask=None) -> np.ndarray:
        S, n = self._sums(values, mask)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.W @ S) / (self.W @ n)

    def mean(self, values, mask=None) -> dict:
        S, n = self._sums(values, mask)
        if n.sum() == 0:
            return {"est": None, "lo": None, "hi": None, "n_cells": 0, "n_clusters": 0}
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = (self.W @ S) / (self.W @ n)
        lo, hi = np.nanpercentile(reps, [2.5, 97.5])
        return {"est": float(S.sum() / n.sum()), "lo": float(lo), "hi": float(hi),
                "n_cells": int(n.sum()), "n_clusters": int((n > 0).sum())}

    def gmean(self, values, mask=None) -> dict:
        """Geometric mean of positive finite values (others are excluded and counted)."""
        v = np.asarray(values, dtype=float)
        sel = np.ones(len(v), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        good = sel & np.isfinite(v) & (v > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            lv = np.where(good, np.log10(np.where(good, v, 1.0)), np.nan)
        r = self.mean(lv, good)
        out = {k: (None if r[k] is None else 10.0 ** r[k]) for k in ("est", "lo", "hi")}
        out.update(n_cells=r["n_cells"], n_clusters=r["n_clusters"], n_excluded=int((sel & ~good).sum()))
        return out


# ---------------------------------------------------------------------------
# 1-2. Policies and the noise sweep
# ---------------------------------------------------------------------------

def plan_fixed(Mp: int, N: int, C_it: float, n: int) -> dict:
    ks = np.arange(k_cap(N) + 1)
    P = grover_p(ks, Mp, N)
    Ct = ks * C_it + 2.0 * n
    kstd, kopt = k_std(Mp, N), k_opt(Mp, N)
    kmax_f = max(1, int(math.ceil(math.pi / 2.0 * math.sqrt(N / Mp))))
    sel = ks <= kmax_f
    obj = np.where(P > 0, Ct / np.maximum(P, 1e-300), np.inf)
    feas = sel & (P >= 0.5)
    kfuse = int(np.argmin(np.where(feas if feas.any() else sel, obj, np.inf)))
    kmax95 = max(kstd, int(math.ceil(math.pi / 2.0 * math.sqrt(N / Mp))))
    ok = (ks <= kmax95) & (P >= 0.95 * P[kstd] - 1e-12)
    return {"standard": kstd, "exact": kopt, "fuse": kfuse, "fuse95": int(np.argmax(ok))}


def plan_noise(Mp: int, N: int, ks, Ct, lam: float, r: float) -> tuple[int, int]:
    P = realised(grover_p(ks, Mp, N), ks, Mp / N, lam, r)
    good = P > 1e-300
    ecs = np.where(good, Ct / np.where(good, P, 1.0), np.inf)
    ecs_q = np.where(good, (ks + 1.0) / np.where(good, P, 1.0), np.inf)
    return int(np.argmin(ecs)), int(np.argmin(ecs_q))


def eval_k(k: int, P_noisy, P_ideal, Ct, cx_it: float, depth_it: float) -> dict:
    P = float(P_noisy[k])
    inv = 1.0 / P if P > 0 else math.inf
    return {"k": float(k), "P": P, "P_ideal_k": float(P_ideal[k]), "ECS": float(Ct[k]) * inv,
            "ECS_q": (k + 1.0) * inv, "runs": inv, "CX_run": k * cx_it, "depth_run": k * depth_it + 2.0,
            "depth_max": k * depth_it + 2.0, "ECX": (k * cx_it * inv) if k else 0.0}


def eval_bbht(N: int, ks, P_noisy, Ct, cx_it: float, depth_it: float) -> dict:
    ups = bbht_bounds(N)
    p_bar = np.array([P_noisy[:u].mean() for u in ups])
    k_bar = np.array([ks[:u].mean() for u in ups])
    c_bar = np.array([Ct[:u].mean() for u in ups])
    reach = np.concatenate([[1.0], np.cumprod(1.0 - p_bar)[:-1]])
    p_pass = float(1.0 - np.prod(1.0 - p_bar))
    runs = float(reach.sum())
    e_k = float((k_bar * reach).sum())
    inv = 1.0 / p_pass if p_pass > 0 else math.inf
    return {"k": e_k / runs, "P": p_pass, "P_ideal_k": math.nan, "ECS": float((c_bar * reach).sum()) * inv,
            "ECS_q": float(((k_bar + 1.0) * reach).sum()) * inv, "runs": runs * inv,
            "CX_run": e_k / runs * cx_it, "depth_run": e_k / runs * depth_it + 2.0,
            "depth_max": (max(ups) - 1) * depth_it + 2.0, "ECX": e_k * cx_it * inv}


def evaluate_policies(cells: pd.DataFrame):
    """Returns (res, plans, best_k1): res[(regime, setting, policy)][metric] arrays over cells;
    plans[regime][policy] the noise-independent k; best_k1[setting] the hindsight-best run with
    k >= 1 at the true M (minimum ECS over k = 1..k_cap), used to compare Grover with k = 0."""
    nC = len(cells)
    res = {(rg, s, p): {m: np.full(nC, np.nan) for m in METRICS} for rg in REGIMES for s, _, _ in SETTINGS for p in POLICIES}
    plans = {rg: {p: np.zeros(nC, dtype=int) for p in FIXED_K} for rg in REGIMES}
    best_k1 = {s: {m: np.full(nC, np.nan) for m in ("k", "ECS", "ECS_q", "ECX")} for s, _, _ in SETTINGS}
    for i, c in enumerate(cells.itertuples(index=False)):
        N, n, M = int(c.N), int(c.n), int(c.M)
        ks = np.arange(k_cap(N) + 1)
        Ct = ks * c.C_it + 2.0 * n
        p_ideal = grover_p(ks, M, N)
        mplan = {"oracle": M, "independence": int(c.M_hat)}
        fixed = {rg: plan_fixed(mplan[rg], N, c.C_it, n) for rg in REGIMES}
        for rg in REGIMES:
            for p in FIXED_K:
                plans[rg][p][i] = fixed[rg][p]
        for slabel, p2, pro in SETTINGS:
            lam = survival(p2, c.CX_it, c.oneq_it)
            r = (1.0 - pro) ** n
            P_noisy = realised(p_ideal, ks, M / N, lam, r)
            bb = eval_bbht(N, ks, P_noisy, Ct, c.CX_it, c.depth_it)
            with np.errstate(divide="ignore"):
                ecs1 = np.where(P_noisy[1:] > 0, Ct[1:] / P_noisy[1:], np.inf)
            j = int(np.argmin(ecs1)) + 1
            best_k1[slabel]["k"][i] = j
            best_k1[slabel]["ECS"][i] = ecs1[j - 1]
            best_k1[slabel]["ECS_q"][i] = float(np.min((ks[1:] + 1.0) / P_noisy[1:]))
            best_k1[slabel]["ECX"][i] = j * c.CX_it / P_noisy[j]
            for rg in REGIMES:
                kna, knaq = plan_noise(mplan[rg], N, ks, Ct, lam, r)
                choice = dict(fixed[rg], noiseaware=kna, noiseaware_q=knaq, k0=0)
                for pol, k in choice.items():
                    out = eval_k(int(k), P_noisy, p_ideal, Ct, c.CX_it, c.depth_it)
                    for m in METRICS:
                        res[(rg, slabel, pol)][m][i] = out[m]
                for m in METRICS:
                    res[(rg, slabel, "bbht")][m][i] = bb[m]
    return res, plans, best_k1


def long_table(cells: pd.DataFrame, res: dict) -> pd.DataFrame:
    keys = cells[["dataset", "query_id", "K", "seed", "N", "M", "M_hat", "n"]].reset_index(drop=True)
    frames = []
    for (rg, s, p), d in res.items():
        fr = keys.copy()
        fr["regime"], fr["setting"], fr["policy"] = rg, s, p
        p2, pro = next((a, b) for lab, a, b in SETTINGS if lab == s)
        fr["p2"], fr["readout"] = p2, pro
        for m in METRICS:
            fr[m] = d[m]
        frames.append(fr)
    return pd.concat(frames, ignore_index=True)


def policy_entry(boot: ClusterBootstrap, res: dict, rg: str, s: str, pol: str, mask=None) -> dict:
    r, std, k0 = res[(rg, s, pol)], res[(rg, s, "standard")], res[(rg, s, "k0")]
    m = np.ones(len(r["P"]), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = r["ECS"] / std["ECS"]
        ok = m & np.isfinite(ratio)
        return {
            "P_mean": boot.mean(r["P"], m),
            "ECS_ratio_vs_standard": boot.gmean(ratio, m),
            "ECS_ratio_vs_standard_median": float(np.median(ratio[ok])) if ok.any() else None,
            "ECS_ratio_vs_k0": boot.gmean(r["ECS"] / k0["ECS"], m),
            "ECSq_ratio_vs_k0": boot.gmean(r["ECS_q"] / k0["ECS_q"], m),
            "ECX_ratio_vs_standard": boot.gmean(r["ECX"] / std["ECX"], m),
            "CX_run_mean": boot.mean(r["CX_run"], m),
            "depth_run_mean": boot.mean(r["depth_run"], m),
            "ECX_mean": boot.mean(r["ECX"], m),
            "share_ECS_below_standard": boot.mean((r["ECS"] < std["ECS"] * (1 - 1e-12)).astype(float), m),
            "retained95_share": boot.mean((r["P"] >= 0.95 * std["P"] - 1e-12).astype(float), m),
            "k_mean": float(np.nanmean(r["k"][m])) if m.any() else None,
            "share_k0": float(np.mean(r["k"][m] == 0)) if m.any() else None,
        }


def flatten_entry(entry: dict) -> dict:
    row = {}
    for key, val in entry.items():
        if isinstance(val, dict):
            for sub in ("est", "lo", "hi"):
                row[f"{key}_{sub}"] = val.get(sub)
            row[f"{key}_n"] = val.get("n_cells")
        else:
            row[key] = val
    return row


# ---------------------------------------------------------------------------
# 3. Break-even analysis
# ---------------------------------------------------------------------------

def solve_p2(log_lam_target, cx, oneq) -> np.ndarray:
    """p2 in (1e-16, 1) with ln lambda(p2) = target (< 0); bisection on log10 p2 (lambda decreases in p2)."""
    t = np.atleast_1d(np.asarray(log_lam_target, dtype=float))
    lo = np.full(t.shape, -16.0)
    hi = np.zeros(t.shape)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        with np.errstate(divide="ignore"):
            g = log_survival(10.0 ** mid, cx, oneq)
        up = g > t
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    return 10.0 ** (0.5 * (lo + hi))


def p2_retain(k: int, Pk: float, f: float, r: float, cx: float, oneq: float, frac: float = RETAIN,
              ref: str = "p2=0") -> float:
    """Largest p2 with P(p2) >= frac P_ref for a fixed k (readout factor r fixed).

    ref 'p2=0': P_ref = P at p2 = 0 with the same readout error; ref 'ideal': P_ref = P_k (no noise).
    nan: k = 0 or P_k <= M/N (success does not decrease with noise); inf: never below the target;
    0: the target is missed already at p2 = 0 (ref 'ideal' only)."""
    if k == 0 or Pk <= f:
        return math.nan
    if ref == "ideal":
        lstar = (frac * Pk - f) / (r * (Pk - f))
    else:
        lstar = frac - (1.0 - frac) * f / (r * (Pk - f))
    if lstar <= 0:
        return math.inf
    if lstar >= 1:
        return 0.0
    return float(solve_p2(math.log(lstar) / k, cx, oneq)[0])


def p2_retain_bbht(N: int, M: int, n: int, cx: float, oneq: float, frac: float = RETAIN) -> float:
    ks = np.arange(k_cap(N) + 1)
    pk = grover_p(ks, M, N)
    f, r = M / N, (1.0 - READOUT) ** n
    ups = bbht_bounds(N)

    def p_pass(p2: float) -> float:
        P = realised(pk, ks, f, survival(p2, cx, oneq), r)
        return float(1.0 - np.prod([1.0 - P[:u].mean() for u in ups]))

    base = p_pass(0.0)
    grid = np.arange(-12.0, -0.2, 0.05)
    vals = np.array([p_pass(10.0 ** g) for g in grid])
    bad = np.flatnonzero(vals < frac * base)
    if len(bad) == 0:
        return math.inf
    j = int(bad[0])
    if j == 0:
        return float(10.0 ** grid[0])
    lo, hi = grid[j - 1], grid[j]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if p_pass(10.0 ** mid) >= frac * base:
            lo = mid
        else:
            hi = mid
    return float(10.0 ** (0.5 * (lo + hi)))


def p2_iterations_stop(N: int, M: int, n: int, cx: float, oneq: float, C_it: float | None = None,
                       pro: float = READOUT) -> float:
    """Smallest p2 from which k = 0 minimises the expected cost to the first verified hit.

    Query units (C_it None): run k costs k + 1; k beats k = 0 iff P(k) > (k + 1) M/N.
    Gate units: run k costs k C_it + 2n; k beats k = 0 iff P(k) > (1 + k C_it/(2n)) M/N.
    Returns 0 if no k >= 1 beats k = 0 even at p2 = 0."""
    ks = np.arange(1, k_cap(N) + 1)
    f, r = M / N, (1.0 - pro) ** n
    gain = r * (grover_p(ks, M, N) - f)
    need = ks * f if C_it is None else ks * C_it / (2.0 * n) * f
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.where(gain > 0, need / gain, np.inf)
    ok = L < 1.0
    if not ok.any():
        return 0.0
    return float(np.max(solve_p2(np.log(L[ok]) / ks[ok], cx, oneq)))


def breakeven_cells(cells: pd.DataFrame, plans: dict) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(cells.itertuples(index=False)):
        N, n, M = int(c.N), int(c.n), int(c.M)
        f, r = M / N, (1.0 - READOUT) ** n
        row = {"dataset": c.dataset, "query_id": c.query_id, "K": int(c.K), "seed": int(c.seed), "N": N, "M": M,
               "f": f, "CX_it": float(c.CX_it), "oneq_it": float(c.oneq_it)}
        for rg in REGIMES:
            for pol in FIXED_K:
                k = int(plans[rg][pol][i])
                row[f"k_{rg}_{pol}"] = k
                row[f"p2_90_{rg}_{pol}"] = p2_retain(k, float(grover_p(k, M, N)), f, r, c.CX_it, c.oneq_it)
                if rg == "oracle":
                    row[f"p2_90ideal_{pol}"] = p2_retain(k, float(grover_p(k, M, N)), f, r, c.CX_it, c.oneq_it, ref="ideal")
            vals = [row[f"p2_90_{rg}_{p}"] for p in FIXED_K if not np.isnan(row[f"p2_90_{rg}_{p}"])]
            row[f"p2_90_{rg}_best"] = max(vals) if vals else math.nan
        vals = [row[f"p2_90ideal_{p}"] for p in FIXED_K if not np.isnan(row[f"p2_90ideal_{p}"])]
        row["p2_90ideal_best"] = max(vals) if vals else math.nan
        row["p2_90_bbht"] = p2_retain_bbht(N, M, n, c.CX_it, c.oneq_it)
        row["p2_stop_queries"] = p2_iterations_stop(N, M, n, c.CX_it, c.oneq_it)
        row["p2_stop_gate"] = p2_iterations_stop(N, M, n, c.CX_it, c.oneq_it, C_it=float(c.C_it))
        row["p2_stop_gate_ideal_readout"] = p2_iterations_stop(N, M, n, c.CX_it, c.oneq_it, C_it=float(c.C_it), pro=0.0)
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_threshold(boot: ClusterBootstrap, vals: np.ndarray, mask: np.ndarray) -> dict:
    v = np.asarray(vals, dtype=float)
    m = np.asarray(mask, dtype=bool)
    sub = v[m]
    out = boot.gmean(v, m & np.isfinite(v) & (v > 0))
    out.pop("n_excluded", None)
    out["median"] = float(np.median(np.where(np.isnan(sub), np.inf, sub))) if len(sub) and not np.isnan(sub).all() else None
    if out["median"] is not None and not np.isfinite(out["median"]):
        out["median"] = None
    out["n_total"] = int(m.sum())
    out["n_inf"] = int(np.isinf(sub).sum())
    out["n_nan"] = int(np.isnan(sub).sum())
    out["n_zero"] = int((sub == 0).sum())
    out["min"] = float(np.nanmin(np.where(np.isinf(sub), np.nan, sub))) if np.isfinite(sub).any() else None
    out["max"] = float(np.nanmax(np.where(np.isinf(sub), np.nan, sub))) if np.isfinite(sub).any() else None
    return out


def loglog_slope(boot: ClusterBootstrap, values, Ns, cellN) -> dict:
    """OLS slope of log10(geometric mean of values per N) on log10 N, with a cluster-bootstrap CI."""
    v = np.asarray(values, dtype=float)
    good = np.isfinite(v) & (v > 0)
    lv = np.where(good, np.log10(np.where(good, v, 1.0)), np.nan)
    x = np.log10(np.asarray(Ns, dtype=float))
    est_y, rep_y = [], []
    for N in Ns:
        m = good & (cellN == N)
        if not m.any():
            return {"slope": None, "lo": None, "hi": None}
        est_y.append(float(np.nanmean(lv[m])))
        rep_y.append(boot.replicates(lv, m))
    Y = np.column_stack(rep_y)
    xc = x - x.mean()
    slope = float(np.dot(xc, np.array(est_y) - np.mean(est_y)) / np.dot(xc, xc))
    ok = np.isfinite(Y).all(axis=1)
    reps = ((Y[ok] - Y[ok].mean(axis=1, keepdims=True)) @ xc) / np.dot(xc, xc)
    lo, hi = np.percentile(reps, [2.5, 97.5]) if len(reps) else (math.nan, math.nan)
    return {"slope": slope, "lo": float(lo), "hi": float(hi), "Ns": [int(N) for N in Ns]}


# ---------------------------------------------------------------------------
# 4. Heuristic (first-submission) cost model versus compiled circuits
# ---------------------------------------------------------------------------

def heuristic_cells(cells: pd.DataFrame) -> pd.DataFrame:
    from src.oracle import estimate_oracle_resources

    rows = []
    for c in cells.itertuples(index=False):
        h = estimate_oracle_resources(int(c.N), parse_conditions(c.labels), alpha_2q=ALPHA, order_factor=1.0)
        row = {"dataset": c.dataset, "query_id": c.query_id, "K": int(c.K), "seed": int(c.seed), "N": int(c.N),
               "M": int(c.M), "H_cx": h["CX_count"], "H_depth": h["oracle_depth"], "H_oneq": h["single_qubit_gate_count"]}
        for model, prefix in (("A", "A_oracle"), ("B", "B_oracle"), ("MS", "B_markedset")):
            for key in ("cx", "depth"):
                comp = float(getattr(c, f"{prefix}_{key}"))
                row[f"{model}_{key}"] = comp
                row[f"relerr_{model}_{key}"] = (row[f"H_{key}"] - comp) / comp if comp > 0 else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Compositional count, validation and synthetic scaling
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def mcx_context_cost(n: int, clean: int, dirty: int) -> tuple[int, int, int]:
    """Compiled (cx, oneq, depth) of one n-control MCX onto a flag qubit with `clean` untouched and
    `dirty` used idle flag qubits.  The dirty qubits get a Hadamard before a barrier so that the
    synthesis sees them as used; the barrier and the Hadamards are subtracted."""
    from qiskit import QuantumCircuit, QuantumRegister

    from src import circuits as C

    idx = QuantumRegister(n, "i")
    regs = [idx, QuantumRegister(1 + clean + dirty, "f")]
    qc, base = QuantumCircuit(*regs), QuantumCircuit(*regs)
    fl = regs[1]
    for d in range(dirty):
        qc.h(fl[1 + clean + d])
        base.h(fl[1 + clean + d])
    if dirty:
        qc.barrier()
        base.barrier()
    qc.mcx(list(idx), fl[0])
    o = C.count_ops(qc)
    if not dirty:
        return o["cx"], o["oneq"], o["depth"]
    b = C.count_ops(base)
    return o["cx"] - b["cx"], o["oneq"] - b["oneq"], o["depth"] - b["depth"]


@lru_cache(maxsize=None)
def mark_context_cost(K: int, n: int) -> tuple[int, int, int]:
    """Flag marking (Z, CZ or H-MCX-H) with the n index qubits idle and used (dirty)."""
    from qiskit import QuantumCircuit, QuantumRegister

    from src import circuits as C

    idx, fl = QuantumRegister(n, "i"), QuantumRegister(K, "f")
    qc, base = QuantumCircuit(idx, fl), QuantumCircuit(idx, fl)
    for q in range(n):
        qc.h(idx[q])
        base.h(idx[q])
    qc.barrier()
    base.barrier()
    C._mark_flags(qc, list(fl))
    o, b = C.count_ops(qc), C.count_ops(base)
    return o["cx"] - b["cx"], o["oneq"] - b["oneq"], o["depth"] - b["depth"]


@lru_cache(maxsize=None)
def markedset_context_cost(n: int, K: int) -> tuple[int, int, int]:
    """One marked-set phase flip: H, MCX(n - 1 index controls -> last index qubit), H; K clean flags idle."""
    from qiskit import QuantumCircuit, QuantumRegister

    from src import circuits as C

    idx = QuantumRegister(n, "i")
    regs = [idx] + ([QuantumRegister(K, "f")] if K else [])
    qc = QuantumCircuit(*regs)
    qc.h(idx[n - 1])
    qc.mcx(list(idx[: n - 1]), idx[n - 1])
    qc.h(idx[n - 1])
    o = C.count_ops(qc)
    return o["cx"], o["oneq"], o["depth"]


def pattern_size(t: int, N: int) -> int:
    return N - t if t > N // 2 else t


def _gray_rank(i: int) -> int:
    r = 0
    while i:
        r ^= i
        i >>= 1
    return r


def x_layers(pattern, n: int) -> tuple[int, int]:
    """X gates and X layers emitted by src.circuits._minterm_pass for a pattern (Gray-code order)."""
    cur = [0] * n
    nx = layers = 0
    for i in sorted(pattern, key=_gray_rank):
        t = 0
        for q in range(n):
            w = 1 - ((i >> q) & 1)
            if cur[q] != w:
                cur[q] = w
                t += 1
        nx += t
        layers += t > 0
    t = sum(cur)
    return nx + t, layers + (t > 0)


def comp_oracle_cx(N: int, t_counts, K: int | None = None) -> int:
    """Compositional CX of the single-stage bitmap oracle from the true counts t_j (written order)."""
    n = int(round(math.log2(N)))
    K = len(t_counts) if K is None else K
    cx = 0
    for p, t in enumerate(t_counts):
        m = pattern_size(int(t), N)
        cx += m * (mcx_context_cost(n, K - 1 - p, p)[0] + mcx_context_cost(n, 0, K - 1)[0])
    return cx + mark_context_cost(K, n)[0]


def comp_oracle_counts(N: int, truths) -> dict:
    n = int(round(math.log2(N)))
    K = len(truths)
    cx = oneq = depth = 0
    for p, tr in enumerate(truths):
        flip = len(tr) > N // 2
        pat = set(range(N)) - set(tr) if flip else set(tr)
        m = len(pat)
        nx, nl = x_layers(pat, n)
        cc, cu = mcx_context_cost(n, K - 1 - p, p), mcx_context_cost(n, 0, K - 1)
        cx += m * (cc[0] + cu[0])
        oneq += m * (cc[1] + cu[1]) + 2 * nx + 2 * int(flip)
        depth += m * (cc[2] + cu[2]) + 2 * nl
    mk = mark_context_cost(K, n)
    return {"cx": cx + mk[0], "oneq": oneq + mk[1], "depth": depth + mk[2]}


def comp_markedset_counts(N: int, marked, K: int) -> dict:
    n = int(round(math.log2(N)))
    pat = set(range(N)) - set(marked) if len(marked) > N // 2 else set(marked)
    nx, nl = x_layers(pat, n)
    c = markedset_context_cost(n, K)
    return {"cx": len(pat) * c[0], "oneq": len(pat) * c[1] + nx, "depth": len(pat) * c[2] + nl}


def context_table(ns, Ks) -> pd.DataFrame:
    rows = []
    for n in ns:
        for K in Ks:
            for p in range(K):
                c = mcx_context_cost(n, K - 1 - p, p)
                rows.append({"n": n, "K": K, "block": f"compute {p + 1}", "clean_idle": K - 1 - p, "dirty_idle": p,
                             "cx": c[0], "oneq": c[1], "depth": c[2]})
            c = mcx_context_cost(n, 0, K - 1)
            rows.append({"n": n, "K": K, "block": "uncompute", "clean_idle": 0, "dirty_idle": K - 1,
                         "cx": c[0], "oneq": c[1], "depth": c[2]})
            mk = mark_context_cost(K, n)
            rows.append({"n": n, "K": K, "block": "mark", "clean_idle": 0, "dirty_idle": n,
                         "cx": mk[0], "oneq": mk[1], "depth": mk[2]})
            ms = markedset_context_cost(n, K)
            rows.append({"n": n, "K": K, "block": "marked-set element", "clean_idle": K, "dirty_idle": 0,
                         "cx": ms[0], "oneq": ms[1], "depth": ms[2]})
    return pd.DataFrame(rows)


def validate_benchmark(cells: pd.DataFrame, truths: dict | None) -> pd.DataFrame:
    rows = []
    for c in cells.itertuples(index=False):
        N, K = int(c.N), int(c.K)
        key = (c.dataset, c.query_id, int(c.seed), N)
        tc = [int(x) for x in str(c.true_counts).split("|")]
        row = {"source": "benchmark", "dataset": c.dataset, "query_id": c.query_id, "K": K, "seed": int(c.seed), "N": N,
               "M": int(c.M)}
        if truths is not None and key in truths:
            comp = comp_oracle_counts(N, truths[key])
            ms = comp_markedset_counts(N, [int(x) for x in str(c.marked).split("|")], K)
        else:
            comp = {"cx": comp_oracle_cx(N, tc, K), "oneq": math.nan, "depth": math.nan}
            ms = {"cx": math.nan, "oneq": math.nan, "depth": math.nan}
        for key2 in ("cx", "oneq", "depth"):
            row[f"B_full_{key2}"] = float(getattr(c, f"B_oracle_{key2}"))
            row[f"B_comp_{key2}"] = float(comp[key2])
            row[f"B_relerr_{key2}"] = comp[key2] / row[f"B_full_{key2}"] - 1.0
            row[f"MS_full_{key2}"] = float(getattr(c, f"B_markedset_{key2}"))
            row[f"MS_comp_{key2}"] = float(ms[key2])
            row[f"MS_relerr_{key2}"] = ms[key2] / row[f"MS_full_{key2}"] - 1.0 if row[f"MS_full_{key2}"] > 0 else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def synthetic_bitmaps(cells: pd.DataFrame, Ns) -> list[dict]:
    """Synthetic cells for the multi-predicate queries: N records drawn with replacement."""
    from src.data_loader import load_all
    from src.query_generator import evaluate_condition

    data = load_all()
    multi = cells[cells["K"] >= 2].groupby(["dataset", "query_id"], sort=True).agg(
        K=("K", "first"), labels=("labels", "first"), A_cx=("A_oracle_cx", "first"),
        A_depth=("A_oracle_depth", "first"), A_oneq=("A_oracle_oneq", "first")).reset_index()
    out = []
    for q in multi.itertuples(index=False):
        full = data[q.dataset]
        conds = parse_conditions(q.labels)
        for N in Ns:
            seed = [11, int(N), DATASET_CODE[q.dataset], int(str(q.query_id)[-3:])]
            rng = np.random.default_rng(seed)
            sub = full.iloc[rng.integers(0, len(full), size=N)].reset_index(drop=True)
            truths = [set(np.flatnonzero(evaluate_condition(sub, c).to_numpy(dtype=bool)).tolist()) for c in conds]
            marked = set.intersection(*truths)
            out.append({"dataset": q.dataset, "query_id": q.query_id, "K": int(q.K), "N": int(N), "seed": seed,
                        "labels": q.labels, "conds": conds, "truths": truths, "marked": marked, "M": len(marked),
                        "A_cx": float(q.A_cx), "A_depth": float(q.A_depth), "A_oneq": float(q.A_oneq)})
    return out


def full_compile(syn: list[dict], Ns, cache: Path, recompile: bool, datasets) -> pd.DataFrame:
    from src import circuits as C

    old = pd.read_csv(cache) if cache.exists() and not recompile else pd.DataFrame()
    rows = []
    for s in syn:
        if s["N"] not in Ns or s["dataset"] not in datasets:
            continue
        tc = "|".join(str(len(t)) for t in s["truths"])
        if len(old):
            hit = old[(old["dataset"] == s["dataset"]) & (old["query_id"] == s["query_id"]) & (old["N"] == s["N"])
                      & (old["true_counts"].astype(str) == tc) & (old["M"] == s["M"])]
            if len(hit):
                rows.append(hit.iloc[0].to_dict())
                continue
        t0 = time.time()
        b = C.count_ops(C.bitmap_oracle(s["N"], s["truths"]))
        ms = C.count_ops(C.marked_set_oracle(s["N"], s["marked"], K=s["K"])) if s["M"] else {"cx": 0, "depth": 0, "oneq": 0}
        row = {"dataset": s["dataset"], "query_id": s["query_id"], "K": s["K"], "N": s["N"], "M": s["M"], "true_counts": tc,
               "B_full_cx": b["cx"], "B_full_depth": b["depth"], "B_full_oneq": b["oneq"],
               "MS_full_cx": ms["cx"], "MS_full_depth": ms["depth"], "MS_full_oneq": ms["oneq"],
               "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        log(f"full compile {s['dataset']} {s['query_id']} N {s['N']}: B cx {b['cx']} ({row['seconds']} s)")
        pd.DataFrame(rows).to_csv(cache, index=False)
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(cache, index=False)
    return df


def synthetic_table(syn: list[dict]) -> pd.DataFrame:
    from src import circuits as C
    from src.oracle import estimate_oracle_resources

    rows = []
    for s in syn:
        N, K = s["N"], s["K"]
        n = int(round(math.log2(N)))
        b = comp_oracle_counts(N, s["truths"])
        ms = comp_markedset_counts(N, s["marked"], K) if s["M"] else {"cx": 0, "oneq": 0, "depth": 0}
        h = estimate_oracle_resources(N, s["conds"], alpha_2q=ALPHA, order_factor=1.0)
        d = C.diffusion_counts(n, idle=K)
        rows.append({"dataset": s["dataset"], "query_id": s["query_id"], "K": K, "N": N, "n": n, "M": s["M"],
                     "seed": "|".join(map(str, s["seed"])),
                     "true_counts": "|".join(str(len(t)) for t in s["truths"]),
                     "B_comp_cx": b["cx"], "B_comp_oneq": b["oneq"], "B_comp_depth": b["depth"],
                     "MS_comp_cx": ms["cx"], "MS_comp_oneq": ms["oneq"], "MS_comp_depth": ms["depth"],
                     "H_cx": h["CX_count"], "H_depth": h["oracle_depth"], "A_cx": s["A_cx"], "A_depth": s["A_depth"],
                     "diff_cx": d["cx"], "diff_oneq": d["oneq"], "diff_depth": d["depth"]})
    return pd.DataFrame(rows)


def linear_fit(x, y) -> dict:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    a, b = np.polyfit(x, y, 1)
    pred = a * x + b
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"a": float(a), "b": float(b), "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else None,
            "max_abs_rel_resid": float(np.max(np.abs(pred / y - 1.0)))}


# ---------------------------------------------------------------------------
# 6. Cohort retrieval (all matches)
# ---------------------------------------------------------------------------

def cohort_cells(cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in cells.itertuples(index=False):
        N, n, M, K = int(c.N), int(c.n), int(c.M), int(c.K)
        t = [int(x) for x in str(c.true_counts).split("|")]
        comp0 = comp_oracle_cx(N, t, K)
        ks = np.arange(k_cap(N) + 1)
        r = (1.0 - READOUT) ** n
        ideal = {"calls": 0.0, "checks": 0.0, "cx": 0.0}
        noisy = {"calls": 0.0, "checks": 0.0, "cx": 0.0, "k0_stages": 0}
        for s in range(M):
            m = M - s
            ratio = comp_oracle_cx(N, [x - s for x in t], K) / comp0
            cx_it = c.B_oracle_cx * ratio + c.B_diff_cx
            oneq_it = c.B_oracle_oneq * ratio + c.B_diff_oneq
            k = k_opt(m, N)
            P = float(grover_p(k, m, N))
            ideal["calls"] += k / P
            ideal["checks"] += 1.0 / P
            ideal["cx"] += k * cx_it / P
            Pn = realised(grover_p(ks, m, N), ks, m / N, survival(COHORT_P2, cx_it, oneq_it), r)
            kq = int(np.argmin((ks + 1.0) / Pn))
            noisy["calls"] += kq / Pn[kq]
            noisy["checks"] += 1.0 / Pn[kq]
            noisy["cx"] += kq * cx_it / Pn[kq]
            noisy["k0_stages"] += int(kq == 0)
        rows.append({"dataset": c.dataset, "query_id": c.query_id, "K": K, "seed": int(c.seed), "N": N, "M": M, "f": M / N,
                     "ideal_oracle_calls": ideal["calls"], "ideal_checks": ideal["checks"],
                     "ideal_queries": ideal["calls"] + ideal["checks"], "ideal_CX": ideal["cx"],
                     "noisy_oracle_calls": noisy["calls"], "noisy_checks": noisy["checks"],
                     "noisy_queries": noisy["calls"] + noisy["checks"], "noisy_CX": noisy["cx"],
                     "noisy_k0_stages": noisy["k0_stages"], "classical_checks": N, "classical_CX": 0,
                     "single_hit_queries_exact": float((k_opt(M, N) + 1) / grover_p(k_opt(M, N), M, N))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 8. Figures
# ---------------------------------------------------------------------------

def setup_matplotlib():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "policy_mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6, "lines.linewidth": 1.1, "lines.markersize": 3.5,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    return plt


def save(fig, out: Path, stem: str) -> list[str]:
    fig.savefig(out / f"{stem}.png", dpi=300)
    fig.savefig(out / f"{stem}.pdf")
    return [f"{stem}.png", f"{stem}.pdf"]


def fig_noisy_success(plt, cells: pd.DataFrame, res: dict, Ns, out: Path) -> list[str]:
    x0 = 1e-7
    xs = [x0 if p == 0 else p for p in P2_SWEEP]
    fig, axes = plt.subplots(1, len(Ns), figsize=(3.5, 2.55), sharey=True)
    for ax, N in zip(np.atleast_1d(axes), Ns):
        mask = (cells["N"] == N).to_numpy()
        for pol in ("standard", "exact", "fuse", "fuse95", "bbht", "noiseaware_q", "k0"):
            ys = [np.nanmean(res[("oracle", s, pol)]["P"][mask]) for s in SWEEP_LABELS]
            face = "white" if pol in ("bbht", "noiseaware_q") else COLORS[pol]
            ax.plot(xs[1:], ys[1:], color=COLORS[pol], marker=MARKERS[pol], linestyle="--" if pol == "k0" else "-",
                    label=LABEL[pol], markerfacecolor=face, markeredgewidth=0.8)
            # p2 = 0 sits off the log scale: isolated marker joined by a dotted segment
            ax.plot(xs[:2], ys[:2], color=COLORS[pol], linestyle=":", linewidth=0.6)
            ax.plot(xs[:1], ys[:1], color=COLORS[pol], marker=MARKERS[pol], linestyle="none", markerfacecolor=face,
                    markeredgewidth=0.8)
        ax.set_xscale("log")
        ax.set_xticks([x0, 1e-6, 1e-4, 1e-2])
        ax.set_xticklabels(["0", r"$10^{-6}$", r"$10^{-4}$", r"$10^{-2}$"])
        ax.set_xlim(5e-8, 2e-2)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"N = {N}")
        ax.set_xlabel("two-qubit error $p_2$")
        ax.grid(True, linewidth=0.3, alpha=0.4)
    np.atleast_1d(axes)[0].set_ylabel("realised success P (mean)")
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02), columnspacing=1.0,
               handlelength=2.0)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    files = save(fig, out, "policy_fig_noisy_success")
    plt.close(fig)
    return files


def source_legend_handles():
    from matplotlib.lines import Line2D

    return [Line2D([], [], color="#666666", marker="o", linestyle="-", label="benchmark cells (compiled)"),
            Line2D([], [], color="#666666", marker="o", linestyle="--", markerfacecolor="white",
                   label="synthetic N, multi-predicate queries")]


def fig_breakeven(plt, be_by_n: pd.DataFrame, out: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    series = (("p2_90_best", "keeps 90% of its $p_2 = 0$ success", COLORS["standard"], "o"),
              ("p2_stop_queries", "iterations stop helping (queries)", COLORS["exact"], "s"))
    for key, lab, col, mk in series:
        for src, filled in (("benchmark", True), ("synthetic", False)):
            d = be_by_n[(be_by_n["source"] == src) & be_by_n[f"{key}_gmean"].notna()].sort_values("N")
            if not len(d):
                continue
            y = d[f"{key}_gmean"].to_numpy(dtype=float)
            lo = d[f"{key}_lo"].to_numpy(dtype=float)
            hi = d[f"{key}_hi"].to_numpy(dtype=float)
            ax.errorbar(d["N"], y, yerr=[y - lo, hi - y], color=col, marker=mk, linestyle="-" if filled else "--",
                        markerfacecolor=col if filled else "white", markeredgewidth=0.8, capsize=1.5, elinewidth=0.6,
                        label=lab if filled else None)
    for name, p in BENCH_LEVELS:
        ax.axhline(p, color="#999999", linewidth=0.5, linestyle=":")
        ax.text(1.0, p, f" {name}", transform=ax.get_yaxis_transform(), fontsize=5.5, color="#666666", va="center")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("database size N")
    ax.set_ylabel("break-even two-qubit error $p_2$")
    ax.grid(True, linewidth=0.3, alpha=0.4)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h + source_legend_handles(), lab + [x.get_label() for x in source_legend_handles()],
              loc="upper right", frameon=False)
    ax.set_ylim(top=ax.get_ylim()[1] * 30)
    fig.tight_layout()
    files = save(fig, out, "policy_fig_breakeven")
    plt.close(fig)
    return files


def fig_oracle_cx(plt, curve: pd.DataFrame, out: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    spec = (("B", "model B: compiled bitmap", COLORS["standard"], "o"),
            ("MS", "marked-set oracle (presupposes answer)", COLORS["fuse95"], "D"),
            ("A", "model A: comparators, no data loading", COLORS["exact"], "s"),
            ("H", "first-submission heuristic", COLORS["fuse"], "^"))
    for key, lab, col, mk in spec:
        d = curve.sort_values("N")
        bench = d[d["source"] == "benchmark"]
        syn = d[d["source"] == "synthetic"]
        ax.plot(bench["N"], bench[f"{key}_mean"], color=col, marker=mk, label=lab)
        if len(syn):
            xs = np.concatenate([bench["N"].to_numpy()[-1:], syn["N"].to_numpy()])
            ys = np.concatenate([bench[f"{key}_mean"].to_numpy()[-1:], syn[f"{key}_mean"].to_numpy()])
            ax.plot(xs, ys, color=col, linestyle="--", linewidth=1.0)
            ax.plot(syn["N"], syn[f"{key}_mean"], color=col, marker=mk, linestyle="none", markerfacecolor="white",
                    markeredgewidth=0.8)
        if key in ("B", "MS"):
            ax.fill_between(d["N"], d[f"{key}_min"], d[f"{key}_max"], color=col, alpha=0.15, linewidth=0)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("database size N")
    ax.set_ylabel("oracle CX count")
    ax.set_ylim(top=ax.get_ylim()[1] * 40)
    ax.grid(True, linewidth=0.3, alpha=0.4)
    h, lab = ax.get_legend_handles_labels()
    extra = source_legend_handles()
    extra[0].set_label("N ≤ 256: compiled (benchmark)")
    extra[1].set_label("N ≥ 512: compositional (synthetic)")
    ax.legend(h + extra, lab + [x.get_label() for x in extra], loc="upper left", frameon=False)
    fig.tight_layout()
    files = save(fig, out, "policy_fig_oracle_cx")
    plt.close(fig)
    return files


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def ci_text(d: dict | None, fmt: str = "{:.3g}") -> str:
    if not d or d.get("est") is None:
        return "n/a"
    return f"{fmt.format(d['est'])} [{fmt.format(d['lo'])}, {fmt.format(d['hi'])}]"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true",
                    help="seed 11, N in {8, 16, 32}, B = 1000, synthetic N in {512, 1024}, full-compile check at N = 64")
    ap.add_argument("--out-dir", default=str(ROOT / "analysis" / "results"))
    ap.add_argument("--boot", type=int, default=None, help="bootstrap resamples (default 10000; 1000 with --quick)")
    ap.add_argument("--cell-costs", default=str(ROOT / "analysis" / "results" / "cell_costs.csv"))
    ap.add_argument("--recompile", action="store_true", help="ignore the cached full compilations of synthetic oracles")
    ap.add_argument("--skip-full-compile", action="store_true", help="skip the full compilation of synthetic oracles")
    ap.add_argument("--full-compile-datasets", default="cleveland,statlog",
                    help="datasets whose synthetic oracles are fully compiled (results are cached in --out-dir)")
    args = ap.parse_args()
    t_start = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    quick = bool(args.quick)
    B = args.boot or (1000 if quick else 10000)
    files: list[str] = []

    cells, source = load_cells(Path(args.cell_costs), quick)
    Ns = sorted(int(x) for x in cells["N"].unique())
    log(f"{len(cells)} cells from {source}; N = {Ns}; B = {B}")
    boot = ClusterBootstrap(cells["cluster"].to_numpy(), B)
    cellN = cells["N"].to_numpy()

    # 1-2. policies and noise sweep --------------------------------------------------
    res, plans, best_k1 = evaluate_policies(cells)
    lt = long_table(cells, res)
    lt.to_csv(out / "policy_cells.csv.gz", index=False, compression="gzip")
    files.append("policy_cells.csv.gz")
    log("policies evaluated")

    table_rows, byn_rows, strata_rows = [], [], []
    table = {}
    for rg in REGIMES:
        for s, p2, pro in SETTINGS:
            for pol in POLICIES:
                e = policy_entry(boot, res, rg, s, pol)
                table.setdefault(rg, {}).setdefault(s, {})[pol] = e
                table_rows.append({"regime": rg, "setting": s, "p2": p2, "readout": pro, "policy": pol, **flatten_entry(e)})
                for N in Ns:
                    eN = policy_entry(boot, res, rg, s, pol, cellN == N)
                    byn_rows.append({"regime": rg, "setting": s, "p2": p2, "readout": pro, "policy": pol, "N": N,
                                     **flatten_entry(eN)})
    strata_settings = ("ideal", "p2=1e-5", "p2=1e-4")
    strata_defs = [("K", f"K={k}", (cells["K"] == k).to_numpy()) for k in sorted(cells["K"].unique())]
    strata_defs += [("M/N", lab, (cells["stratum_MN"] == lab).to_numpy()) for lab in ("M/N<1/4", "M/N>=1/4")]
    strata = {}
    for rg in REGIMES:
        for s in strata_settings:
            for kind, lab, m in strata_defs:
                for pol in POLICIES:
                    e = policy_entry(boot, res, rg, s, pol, m)
                    strata.setdefault(rg, {}).setdefault(s, {}).setdefault(lab, {})[pol] = {
                        "P_mean": e["P_mean"], "ECS_ratio_vs_standard": e["ECS_ratio_vs_standard"],
                        "ECS_ratio_vs_standard_median": e["ECS_ratio_vs_standard_median"],
                        "ECSq_ratio_vs_k0": e["ECSq_ratio_vs_k0"], "share_k0": e["share_k0"],
                        "share_ECS_below_standard": e["share_ECS_below_standard"]}
                    strata_rows.append({"regime": rg, "setting": s, "stratum_kind": kind, "stratum": lab, "policy": pol,
                                        **flatten_entry(e)})
    pd.DataFrame(table_rows).to_csv(out / "policy_table.csv", index=False)
    pd.DataFrame(byn_rows).to_csv(out / "policy_by_N.csv", index=False)
    pd.DataFrame(strata_rows).to_csv(out / "policy_strata.csv", index=False)
    files += ["policy_table.csv", "policy_by_N.csv", "policy_strata.csv"]
    log("policy summaries written")

    # gate cost: does any run with k >= 1 beat k = 0 (sampling)?
    gate = {}
    for s, _, _ in SETTINGS:
        k0 = res[("oracle", s, "k0")]["ECS"]
        k0q = res[("oracle", s, "k0")]["ECS_q"]
        ent = {
            "cells_best_k1_below_k0_gate": int((best_k1[s]["ECS"] < k0).sum()),
            "best_k1_ECS_over_k0": boot.gmean(best_k1[s]["ECS"] / k0),
            "best_k1_ECS_over_k0_by_N": {int(N): boot.gmean(best_k1[s]["ECS"] / k0, cellN == N) for N in Ns},
            "cells_best_k1_below_k0_queries": int((best_k1[s]["ECS_q"] < k0q).sum()),
            "best_k1_ECSq_over_k0_by_N": {int(N): boot.gmean(best_k1[s]["ECS_q"] / k0q, cellN == N) for N in Ns},
            "best_k1_ECX_by_N": {int(N): boot.gmean(best_k1[s]["ECX"], cellN == N) for N in Ns},
        }
        for rg in REGIMES:
            ent[f"cells_noiseaware_gate_k_positive_{rg}"] = int((res[(rg, s, "noiseaware")]["k"] > 0).sum())
        gate[s] = ent

    # 3. break-even ------------------------------------------------------------------
    be = breakeven_cells(cells, plans)
    be.to_csv(out / "policy_breakeven_cells.csv", index=False)
    files.append("policy_breakeven_cells.csv")
    be_rows, be_json = [], {}
    keys = ["p2_90_oracle_best"] + [f"p2_90_oracle_{p}" for p in FIXED_K] + [f"p2_90_independence_{p}" for p in FIXED_K] + [
        "p2_90_independence_best", "p2_90_bbht", "p2_90ideal_best", "p2_stop_queries", "p2_stop_gate"]
    for N in Ns:
        mN = cellN == N
        entry = {key: summarise_threshold(boot, be[key].to_numpy(dtype=float), mN) for key in keys}
        be_json[int(N)] = entry
        row = {"source": "benchmark", "N": N}
        for key, nm in (("p2_90_oracle_best", "p2_90_best"), ("p2_stop_queries", "p2_stop_queries")):
            row[f"{nm}_gmean"], row[f"{nm}_lo"], row[f"{nm}_hi"] = entry[key]["est"], entry[key]["lo"], entry[key]["hi"]
            row[f"{nm}_median"], row[f"{nm}_n_inf"], row[f"{nm}_n_nan"], row[f"{nm}_n_zero"] = (
                entry[key]["median"], entry[key]["n_inf"], entry[key]["n_nan"], entry[key]["n_zero"])
        for p in FIXED_K:
            row[f"p2_90_{p}_gmean"] = entry[f"p2_90_oracle_{p}"]["est"]
        row["p2_90_bbht_gmean"] = entry["p2_90_bbht"]["est"]
        e = entry["p2_90ideal_best"]
        row["p2_90ideal_best_gmean"], row["p2_90ideal_best_lo"], row["p2_90ideal_best_hi"] = e["est"], e["lo"], e["hi"]
        row["p2_90ideal_best_n_zero"] = e["n_zero"]
        row["cells_gate_iterations_help"] = int((be.loc[mN, "p2_stop_gate"] > 0).sum())
        row["mean_CX_it"] = float(be.loc[mN, "CX_it"].mean())
        be_rows.append(row)
    slopes = {
        "p2_90_best_vs_N": loglog_slope(boot, be["p2_90_oracle_best"], Ns, cellN),
        "p2_stop_queries_vs_N": loglog_slope(boot, be["p2_stop_queries"], Ns, cellN),
        "CX_it_vs_N": loglog_slope(boot, cells["CX_it"], Ns, cellN),
    }
    log("break-even computed")

    # 4. heuristic versus compiled ------------------------------------------------------
    he = heuristic_cells(cells)
    he.to_csv(out / "policy_heuristic_cells.csv", index=False)
    files.append("policy_heuristic_cells.csv")
    he_rows, he_json = [], {}
    for N in Ns:
        mN = (he["N"] == N).to_numpy()
        ent = {}
        row = {"N": N, "H_cx": float(he.loc[mN, "H_cx"].mean()), "H_depth": float(he.loc[mN, "H_depth"].mean())}
        for model in ("A", "B", "MS"):
            for key in ("cx", "depth"):
                v = he[f"relerr_{model}_{key}"].to_numpy(dtype=float)
                e = boot.mean(v, mN)
                e["min"], e["max"] = float(np.nanmin(v[mN])), float(np.nanmax(v[mN]))
                e["share_underestimates"] = float(np.mean(v[mN] < 0))
                e["mean_compiled"] = float(he.loc[mN, f"{model}_{key}"].mean())
                ent[f"{model}_{key}"] = e
                row[f"{model}_{key}_compiled_mean"] = e["mean_compiled"]
                row[f"relerr_{model}_{key}_mean"], row[f"relerr_{model}_{key}_lo"], row[f"relerr_{model}_{key}_hi"] = (
                    e["est"], e["lo"], e["hi"])
                row[f"relerr_{model}_{key}_min"], row[f"relerr_{model}_{key}_max"] = e["min"], e["max"]
        he_json[int(N)] = ent
        he_rows.append(row)
    pd.DataFrame(he_rows).to_csv(out / "policy_heuristic_by_N.csv", index=False)
    hq = he.groupby(["dataset", "query_id", "K", "N"], sort=True)[
        ["H_cx", "H_depth", "A_cx", "A_depth", "B_cx", "B_depth", "MS_cx", "MS_depth"]
        + [f"relerr_{m}_{k}" for m in ("A", "B", "MS") for k in ("cx", "depth")]].mean().reset_index()
    hq.to_csv(out / "policy_heuristic_by_query.csv", index=False)
    files += ["policy_heuristic_by_N.csv", "policy_heuristic_by_query.csv"]
    log("heuristic check done")

    # 5. compositional count, validation, synthetic scaling --------------------------------
    truths = load_truths(cells)
    syn_ns = SYNTH_NS[quick]
    syn = synthetic_bitmaps(cells, syn_ns + FULLCOMPILE_NS[quick] if FULLCOMPILE_NS[quick][0] not in syn_ns else syn_ns)
    ns_needed = sorted(set(int(x) for x in cells["n"]) | {int(round(math.log2(s["N"]))) for s in syn})
    ctx = context_table(ns_needed, sorted(set(int(k) for k in cells["K"]) | {s["K"] for s in syn}))
    ctx.to_csv(out / "policy_mcx_context.csv", index=False)
    files.append("policy_mcx_context.csv")
    log("MCX context table compiled")
    val = validate_benchmark(cells, truths)
    full_df = pd.DataFrame()
    fc_datasets = [d.strip() for d in args.full_compile_datasets.split(",") if d.strip()]
    if not args.skip_full_compile:
        full_df = full_compile(syn, FULLCOMPILE_NS[quick], out / "policy_scaling_fullcompile.csv", args.recompile, fc_datasets)
        files.append("policy_scaling_fullcompile.csv")
    syn_tab = synthetic_table(syn)
    if len(full_df):
        fd = full_df[["dataset", "query_id", "N", "B_full_cx", "B_full_depth", "B_full_oneq", "MS_full_cx", "MS_full_depth",
                      "MS_full_oneq"]]
        vs = syn_tab.merge(fd, on=["dataset", "query_id", "N"], how="inner")
        vrows = []
        for v in vs.itertuples(index=False):
            row = {"source": "synthetic", "dataset": v.dataset, "query_id": v.query_id, "K": v.K, "seed": v.seed, "N": v.N,
                   "M": v.M}
            for key in ("cx", "oneq", "depth"):
                for model in ("B", "MS"):
                    full_v, comp_v = float(getattr(v, f"{model}_full_{key}")), float(getattr(v, f"{model}_comp_{key}"))
                    row[f"{model}_full_{key}"], row[f"{model}_comp_{key}"] = full_v, comp_v
                    row[f"{model}_relerr_{key}"] = comp_v / full_v - 1.0 if full_v > 0 else math.nan
            vrows.append(row)
        val = pd.concat([val, pd.DataFrame(vrows)], ignore_index=True)
    val.to_csv(out / "policy_scaling_validation.csv", index=False)
    files.append("policy_scaling_validation.csv")
    validation = {}
    for (src, N), g in val.groupby(["source", "N"]):
        validation[f"{src} N={int(N)}"] = {
            f"{model}_{key}": {"mean": float(g[f"{model}_relerr_{key}"].mean()), "min": float(g[f"{model}_relerr_{key}"].min()),
                               "max": float(g[f"{model}_relerr_{key}"].max()), "n": int(g[f"{model}_relerr_{key}"].notna().sum())}
            for model in ("B", "MS") for key in ("cx", "oneq", "depth")}
        validation[f"{src} N={int(N)}"]["by_K_B_cx_mean"] = {int(k): float(gk["B_relerr_cx"].mean()) for k, gk in g.groupby("K")}
    syn_main = syn_tab[syn_tab["N"].isin(syn_ns)].copy()
    syn_main.to_csv(out / "policy_scaling_synthetic.csv", index=False)
    files.append("policy_scaling_synthetic.csv")

    # curves for figure (c): the 10 multi-predicate queries at every N
    multi = cells[cells["K"] >= 2]
    curve_rows = []
    for N in Ns:
        g = multi[multi["N"] == N].groupby(["dataset", "query_id"])[
            ["B_oracle_cx", "B_markedset_cx", "A_oracle_cx"]].mean()
        h = he[(he["K"] >= 2) & (he["N"] == N)].groupby(["dataset", "query_id"])["H_cx"].mean()
        if not len(g):
            continue
        curve_rows.append({"source": "benchmark", "N": N, "B_mean": g["B_oracle_cx"].mean(), "B_min": g["B_oracle_cx"].min(),
                           "B_max": g["B_oracle_cx"].max(), "MS_mean": g["B_markedset_cx"].mean(),
                           "MS_min": g["B_markedset_cx"].min(), "MS_max": g["B_markedset_cx"].max(),
                           "A_mean": g["A_oracle_cx"].mean(), "H_mean": h.mean(), "n_queries": len(g)})
    for N in syn_ns:
        g = syn_main[syn_main["N"] == N]
        gm = g[g["M"] > 0]  # the marked-set oracle is empty when a synthetic sample has no match
        curve_rows.append({"source": "synthetic", "N": N, "B_mean": g["B_comp_cx"].mean(), "B_min": g["B_comp_cx"].min(),
                           "B_max": g["B_comp_cx"].max(), "MS_mean": gm["MS_comp_cx"].mean(), "MS_min": gm["MS_comp_cx"].min(),
                           "MS_max": gm["MS_comp_cx"].max(), "A_mean": g["A_cx"].mean(), "H_mean": g["H_cx"].mean(),
                           "n_queries": len(g), "n_queries_M0": int((g["M"] == 0).sum())})
    curve = pd.DataFrame(curve_rows)
    fits = {"per_query": [], "pooled_mean": None}
    for (ds, qid), g in syn_main.groupby(["dataset", "query_id"]):
        fq = linear_fit(g["N"], g["B_comp_cx"])
        fq.update(dataset=ds, query_id=qid, K=int(g["K"].iloc[0]),
                  CX_per_record={int(N): float(cx / N) for N, cx in zip(g["N"], g["B_comp_cx"])})
        fits["per_query"].append(fq)
    pooled = curve[curve["source"] == "synthetic"]
    if len(pooled) >= 2:
        fits["pooled_mean"] = linear_fit(pooled["N"], pooled["B_mean"])
        fits["pooled_mean"]["Ns"] = [int(x) for x in pooled["N"]]
        fits["pooled_mean"]["CX_per_record"] = {int(N): float(v / N) for N, v in zip(pooled["N"], pooled["B_mean"])}
        # the per-record cost grows with n = log2 N (one n-control MCX per pattern element)
        nlog = pooled["N"].to_numpy(dtype=float) * np.log2(pooled["N"].to_numpy(dtype=float))
        fits["pooled_mean_NlogN"] = linear_fit(nlog, pooled["B_mean"])
        fits["pooled_mean_NlogN"]["model"] = "CX ~ c N log2 N + d"
        allc = curve.sort_values("N")
        sl = np.polyfit(np.log10(allc["N"].astype(float)), np.log10(allc["B_mean"].astype(float)), 1)[0]
        fits["loglog_slope_B_all_N"] = {"slope": float(sl), "Ns": [int(x) for x in allc["N"]]}
        fits["a_range_per_query"] = [float(min(f["a"] for f in fits["per_query"])), float(max(f["a"] for f in fits["per_query"]))]
        fits["R2_min_per_query"] = float(min(f["R2"] for f in fits["per_query"]))
    log("scaling done")

    # break-even at synthetic N (oracle regime, compositional per-iteration cost)
    syn_be = []
    for s in syn_main.itertuples(index=False):
        if s.M <= 0 or s.M >= s.N:
            continue
        N, n, M = int(s.N), int(s.n), int(s.M)
        cx_it, oneq_it = float(s.B_comp_cx + s.diff_cx), float(s.B_comp_oneq + s.diff_oneq)
        C_it = oneq_it + ALPHA * cx_it
        kp = plan_fixed(M, N, C_it, n)
        f, r = M / N, (1.0 - READOUT) ** n
        row = {"dataset": s.dataset, "query_id": s.query_id, "N": N, "M": M, "CX_it": cx_it}
        p90 = {p: p2_retain(kp[p], float(grover_p(kp[p], M, N)), f, r, cx_it, oneq_it) for p in FIXED_K}
        finite = [v for v in p90.values() if not np.isnan(v)]
        row.update({f"p2_90_{p}": v for p, v in p90.items()})
        row["p2_90_best"] = max(finite) if finite else math.nan
        p90i = [p2_retain(kp[p], float(grover_p(kp[p], M, N)), f, r, cx_it, oneq_it, ref="ideal") for p in FIXED_K]
        p90i = [v for v in p90i if not np.isnan(v)]
        row["p2_90ideal_best"] = max(p90i) if p90i else math.nan
        row.update({f"k_{p}": kp[p] for p in FIXED_K})
        row["p2_stop_queries"] = p2_iterations_stop(N, M, n, cx_it, oneq_it)
        row["p2_stop_gate"] = p2_iterations_stop(N, M, n, cx_it, oneq_it, C_it=C_it)
        syn_be.append(row)
    syn_be = pd.DataFrame(syn_be)
    syn_be_json = {}
    if len(syn_be):
        sboot = ClusterBootstrap((syn_be["dataset"] + "|" + syn_be["query_id"]).to_numpy(), B)
        sN = syn_be["N"].to_numpy()
        for N in syn_ns:
            mN = sN == N
            if not mN.any():
                continue
            ent = {key: summarise_threshold(sboot, syn_be[key].to_numpy(dtype=float), mN)
                   for key in ("p2_90_best", "p2_90ideal_best", "p2_stop_queries", "p2_stop_gate")}
            syn_be_json[int(N)] = ent
            row = {"source": "synthetic", "N": int(N), "mean_CX_it": float(syn_be.loc[mN, "CX_it"].mean()),
                   "cells_gate_iterations_help": int((syn_be.loc[mN, "p2_stop_gate"] > 0).sum())}
            for key in ("p2_90_best", "p2_stop_queries"):
                row[f"{key}_gmean"], row[f"{key}_lo"], row[f"{key}_hi"] = ent[key]["est"], ent[key]["lo"], ent[key]["hi"]
                row[f"{key}_median"], row[f"{key}_n_inf"], row[f"{key}_n_nan"], row[f"{key}_n_zero"] = (
                    ent[key]["median"], ent[key]["n_inf"], ent[key]["n_nan"], ent[key]["n_zero"])
            be_rows.append(row)
    be_by_n = pd.DataFrame(be_rows)
    be_by_n.to_csv(out / "policy_breakeven_by_N.csv", index=False)
    files.append("policy_breakeven_by_N.csv")

    # 6. cohort retrieval ----------------------------------------------------------------
    co = cohort_cells(cells)
    co.to_csv(out / "policy_cohort_cells.csv", index=False)
    files.append("policy_cohort_cells.csv")
    cohort = {}
    for N in Ns + ["all"]:
        mN = np.ones(len(co), dtype=bool) if N == "all" else (co["N"] == N).to_numpy()
        ent = {}
        for lab, col in (("ideal", "ideal_queries"), ("noisy", "noisy_queries")):
            ratio = co[col].to_numpy(dtype=float) / co["classical_checks"].to_numpy(dtype=float)
            ent[f"{lab}_queries_over_scan"] = boot.gmean(ratio, mN)
            ent[f"{lab}_share_fewer_queries_than_scan"] = boot.mean((ratio < 1).astype(float), mN)
            ent[f"{lab}_CX_mean"] = boot.mean(co[col.replace("queries", "CX")].to_numpy(dtype=float), mN)
            ent[f"{lab}_oracle_calls_mean"] = boot.mean(co[col.replace("queries", "oracle_calls")].to_numpy(dtype=float), mN)
            for stratum, ms in (("M/N<1/4", co["f"] < 0.25), ("M/N>=1/4", co["f"] >= 0.25)):
                ent[f"{lab}_queries_over_scan_{stratum}"] = boot.gmean(ratio, mN & ms.to_numpy())
                ent[f"{lab}_share_fewer_{stratum}"] = boot.mean((ratio < 1).astype(float), mN & ms.to_numpy())
        ent["M_mean"] = float(co.loc[mN, "M"].mean())
        cohort[str(N)] = ent
    log("cohort retrieval done")

    # 8. figures -------------------------------------------------------------------------
    plt = setup_matplotlib()
    fig_ns = [N for N in FIG_NS[quick] if N in Ns]
    files += fig_noisy_success(plt, cells, res, fig_ns, out)
    files += fig_breakeven(plt, be_by_n, out)
    files += fig_oracle_cx(plt, curve, out)
    log("figures written")

    # 7. headline numbers and summary ------------------------------------------------------
    ideal_or, ideal_ind = table["oracle"]["ideal"], table["independence"]["ideal"]
    headline = {
        "gate_cost_k0_dominates": {
            "cells_where_best_k_ge1_run_beats_k0_ideal": gate["ideal"]["cells_best_k1_below_k0_gate"],
            "cells_where_any_k_beats_k0_gate_ideal_readout0": int((be["p2_stop_gate_ideal_readout"] > 0).sum()),
            "cells_where_any_k_beats_k0_gate_p2_0": int((be["p2_stop_gate"] > 0).sum()),
            "best_k_ge1_ECS_over_k0_ideal": gate["ideal"]["best_k1_ECS_over_k0"],
            "best_k_ge1_ECS_over_k0_by_N_ideal": gate["ideal"]["best_k1_ECS_over_k0_by_N"],
            "best_k_ge1_queries_over_k0_by_N_ideal": gate["ideal"]["best_k1_ECSq_over_k0_by_N"],
            "best_k_ge1_expected_CX_to_hit_by_N_ideal": gate["ideal"]["best_k1_ECX_by_N"],
        },
        "M/N<1/4": {rg: {s: {pol: strata[rg][s]["M/N<1/4"][pol] for pol in POLICIES} for s in ("ideal", "p2=1e-4")}
                    for rg in REGIMES},
        "n_cells_M/N<1/4": int((cells["f"] < 0.25).sum()),
        "ideal_oracle_regime": {pol: {"P_mean": ideal_or[pol]["P_mean"],
                                      "ECS_ratio_vs_standard": ideal_or[pol]["ECS_ratio_vs_standard"],
                                      "ECX_ratio_vs_standard": ideal_or[pol]["ECX_ratio_vs_standard"],
                                      "ECSq_ratio_vs_k0": ideal_or[pol]["ECSq_ratio_vs_k0"]} for pol in POLICIES},
        "ideal_independence_regime": {pol: {"P_mean": ideal_ind[pol]["P_mean"],
                                            "ECS_ratio_vs_standard": ideal_ind[pol]["ECS_ratio_vs_standard"],
                                            "ECSq_ratio_vs_k0": ideal_ind[pol]["ECSq_ratio_vs_k0"]} for pol in POLICIES},
        "noisy_success_oracle_regime": {s: {pol: table["oracle"][s][pol]["P_mean"] for pol in POLICIES} for s in SWEEP_LABELS},
        "noiseaware_q_share_k0_oracle": {s: table["oracle"][s]["noiseaware_q"]["share_k0"] for s, _, _ in SETTINGS},
    }
    with np.errstate(divide="ignore", invalid="ignore"):
        headline["independence_vs_oracle_ECS_ratio_ideal"] = {
            pol: boot.gmean(res[("independence", "ideal", pol)]["ECS"] / res[("oracle", "ideal", pol)]["ECS"])
            for pol in ("standard", "exact", "fuse", "fuse95", "noiseaware_q")}
        # sensitivity: each hand-written query shared by both datasets counts as one cluster
        bsh = ClusterBootstrap(cells["labels"].to_numpy(), B)
        k0e = res[("oracle", "ideal", "k0")]["ECS"]
        low = (cells["f"] < 0.25).to_numpy()
        headline["shared_cluster_sensitivity"] = {
            "n_clusters": int(bsh.C),
            "ECS_ratio_vs_standard_ideal": {
                rg: {pol: bsh.gmean(res[(rg, "ideal", pol)]["ECS"] / res[(rg, "ideal", "standard")]["ECS"])
                     for pol in ("exact", "fuse", "fuse95", "bbht", "noiseaware_q")} for rg in REGIMES},
            "ECS_ratio_vs_standard_ideal_M/N<1/4": {
                rg: {pol: bsh.gmean(res[(rg, "ideal", pol)]["ECS"] / res[(rg, "ideal", "standard")]["ECS"], low)
                     for pol in ("exact", "fuse", "fuse95", "bbht", "noiseaware_q")} for rg in REGIMES},
            "P_mean_ideal_oracle": {pol: bsh.mean(res[("oracle", "ideal", pol)]["P"]) for pol in POLICIES},
            "best_k_ge1_ECS_over_k0_ideal": bsh.gmean(best_k1["ideal"]["ECS"] / k0e),
        }
    summary = {
        "meta": {"script": "analysis/compiled_policy_study.py", "quick": quick, "cell_costs": source, "n_cells": int(len(cells)),
                 "cells_excluded_M0_or_MN": int(boot.C * cells["seed"].nunique() * len(Ns) - len(cells)),
                 "synthetic_samples_with_M0": [f"{s['dataset']} {s['query_id']} N={s['N']}" for s in syn if s["M"] == 0],
                 "n_clusters": int(boot.C), "bootstrap": {"B": B, "seed": SEED, "unit": "(dataset, query) cluster",
                                                           "interval": "percentile 95%"},
                 "Ns": Ns, "settings": [{"label": s, "p2": p2, "p1": p2 / 10.0, "readout": pro} for s, p2, pro in SETTINGS],
                 "policies": {p: LABEL[p] for p in POLICIES}, "regimes": list(REGIMES), "alpha": ALPHA,
                 "cells_M_over_N_ge_quarter": int((cells["f"] >= 0.25).sum()),
                 "runtime_s": None},
        "definitions": {
            "per_iteration": "CX_it = B_oracle_cx + B_diff_cx; oneq_it = B_oracle_oneq + B_diff_oneq; depth_it = B_oracle_depth + B_diff_depth; C_it = oneq_it + 10 CX_it",
            "run": "C_total(k) = k C_it + 2n; CX_run = k CX_it; depth_run = k depth_it + 2",
            "noise": "lambda = (1-p2)^CX_it (1-p2/10)^oneq_it; P = r lambda^k (P_k - M/N) + M/N, r = (1-readout)^n",
            "ECS": "C_total(k)/P; ECS_q = (k+1)/P (k oracle calls + one classical check per run); ECX = k CX_it/P",
            "bbht": "bounds u_r of src.metrics.bbht_schedule; per-round means over k in {0..u_r-1}; E[C] = sum_r C_r prod_{s<r}(1-P_s); ECS = E[C]/(1 - prod_r(1-P_r)); P reported = pass success; CX_run and depth_run per executed circuit; depth_max = deepest circuit",
            "p2_90": "largest p2 with P(p2) >= 0.9 P(p2=0), readout 0.01 at both; best = max over standard, exact, Fuse, Fuse-95 (k >= 1 only); nan if k = 0 or P_k <= M/N",
            "p2_stop": "smallest p2 from which k = 0 minimises the expected cost to the first verified hit (true M, known lambda, readout 0.01); 0 = iterations never help",
            "M_hat": "clip(round(N prod_j s_j), 1, N - 1)",
        },
        "policy_table": table,
        "strata": strata,
        "gate_cost_vs_k0": gate,
        "headline": headline,
        "breakeven": {"benchmark_by_N": be_json, "synthetic_by_N": syn_be_json, "loglog_slopes": slopes},
        "heuristic_vs_compiled": {"by_N": he_json,
                                  "note": "signed relative error (heuristic - compiled)/compiled; heuristic = src.oracle.estimate_oracle_resources(order_factor=1)"},
        "scaling": {"synthetic_Ns": list(syn_ns), "full_compile_Ns": list(FULLCOMPILE_NS[quick]) if not args.skip_full_compile else [],
                    "validation_relerr_comp_vs_full": validation, "fit_CX_aN_plus_b": fits,
                    "curve": curve.to_dict(orient="records"),
                    "mcx_context_cx": {f"n={int(n)}": {f"K={int(k)} {b}": int(cx) for k, b, cx in
                                                       zip(g["K"], g["block"], g["cx"])} for n, g in ctx.groupby("n")},
                    "sampling": "N records drawn with replacement from the full dataset; seed sequence (11, N, dataset code, query number)"},
        "cohort": {"by_N": cohort,
                   "assumptions": [
                       "known number of remaining matches (oracle information); the search stops after the M-th verified hit",
                       "a found record is removed: it becomes false for every predicate and the oracle is recompiled (compositional CX ratio applied to the compiled cell oracle)",
                       "noiseless: exact rule k_opt(m) at each stage; noisy: p2 = 1e-4, readout 0.01, k minimising (k + 1)/P per stage",
                       "queries = oracle calls (Grover iterations) + classical record checks (one per measured index); the scan costs N record checks and no quantum gates",
                       "certifying that no match remains without knowing M is not costed, so the quantum figures are lower bounds"]},
        "files": files + ["policy_summary.json"],
    }
    summary["meta"]["runtime_s"] = round(time.time() - t_start, 1)
    (out / "policy_summary.json").write_text(json.dumps(jsonable(summary), indent=1), encoding="utf-8")
    log(f"wrote {len(files) + 1} files to {out} in {time.time() - t_start:.0f} s")
    print("Fuse ECS / standard (ideal, oracle):", ci_text(ideal_or["fuse"]["ECS_ratio_vs_standard"]))
    print("best k>=1 ECS / k0 ECS (ideal):", ci_text(gate["ideal"]["best_k1_ECS_over_k0"]))


if __name__ == "__main__":
    main()
