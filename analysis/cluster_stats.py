#!/usr/bin/env python3
"""Cluster-aware paired statistics for CARE-QSearch benchmark results.

Background
----------
The benchmark evaluates every method on the same cells (dataset x query x seed x N) under up
to 26 settings (shot count, noise level, missingness level, missing-value policy). Within a
cell the query and the record subset are fixed, and the analytic resource metrics do not
depend on the setting, so the settings are not independent replications of a comparison.
The unit of replication is the query: 16 (dataset, query) clusters, of which the five
hand-written queries are the same definitions on both datasets.

What the script does
--------------------
1. Reads one or more raw result files (first-submission format or the v3 format) and
   concatenates them. Columns that a format lacks are treated as missing.
2. Removes, and counts, (a) exact duplicate rows, (b) rows that repeat an earlier row except
   for the run identifier and wall-clock timings, (c) rows that repeat a row of the other
   missing-value policy (the strict and candidate-preserving policies coincide when no
   attribute used by the query is missing), and (d) rows whose marked set is empty after
   missingness (M = 0): the v3 flag ``excluded_zero_match``, an effective-M column equal to 0,
   or, in first-submission files, quantum rows with ``candidate_set_size == 0``.
3. Pairs each method with a baseline at the finest design level (dataset, seed, N, query,
   shots, noise level, missingness, missing-value policy; plus the information regime when
   the file has one) and aggregates the paired differences to cells and to queries.
4. For each metric reports the mean and the median paired difference with percentile
   bootstrap 95% intervals (B = 10000; every resampling block starts from
   numpy.random.default_rng(20261208)) under four resampling units: pairs (naive), cells,
   (dataset, query) clusters, and clusters in which each hand-written query shared by both
   datasets forms one cluster. The mean also gets a cluster-robust t interval with C - 1
   degrees of freedom.
5. Metrics with sampling noise (paired differences that change with the shot count while all
   other design factors are fixed) get an exact two-sided sign test on the query-cluster mean
   differences, with the Holm step-down adjustment over the reported family. Deterministic
   metrics get no p-value; the number of clusters with a negative or positive mean is given.
6. Repeats the estimates in strata of M/N (< 1/4 and >= 1/4, with M the marked count of the
   cell before missingness) and of K.

Usage (from the repository root)
--------------------------------
  python analysis/cluster_stats.py --raw output/raw_results/raw_results.csv \
      --baseline standard_grover standard_grover_exact --out-prefix stats_v3
  python analysis/cluster_stats.py --raw "<dir>/shard*/output/raw_results/raw_results.csv" \
      --baseline standard_grover standard_grover_exact --out-prefix stats_legacy --compare-published
  python analysis/cluster_stats.py --quick --out-dir <dir>
  python analysis/cluster_stats.py --self-test

Without --raw the script reads output/raw_results/raw_results.csv (or the files listed in the
environment variable CARE_RAW_RESULTS); if neither exists it runs the synthetic self-test.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "analysis" / "results"
DEFAULT_RAW = ROOT / "output" / "raw_results" / "raw_results.csv"

SEED = 20261208
PUBLISHED_SEED = 20261204  # seed of the first submission's bootstrap (analysis/exact_k_bootstrap.py)
B_FULL = 10_000
B_QUICK = 1_000
ALPHA = 0.05
MIN_CLUSTERS_FOR_TEST = 6

CELL_KEYS = ["dataset", "query_id", "seed", "N"]
SETTING_KEYS = ["shots", "noise_level", "missingness", "missing_policy"]
EXTRA_SETTING_COLUMNS = ["noise_p2", "p2", "noise_pro", "pro", "p1", "noise_two_qubit_depolarizing",
                         "noise_readout", "alpha", "noise_model"]
REGIME_COL = "info_regime"
POLICY_COL = "missing_policy"
ID_COLUMNS = {"experiment_id", "run_id", "row_id"}
PUBLISHED_PAIR_KEYS = ["dataset", "seed", "N", "query_id", "shots", "noise_level", "missingness"]

# canonical metric -> candidate raw columns (row-wise coalesced in this order)
METRIC_SOURCES = {
    "success": ["success_probability", "success", "realised_success", "P_success"],
    "total_cost": ["total_cost", "C_total", "total_resource_cost"],
    "ECS": ["ECS", "ecs"],
    "RAQC": ["RAQC", "raqc"],
    "cx_total": ["total_cx", "cx_total", "TotalCXCost"],
}
METRIC_DESCRIPTIONS = {
    "success": "realised success probability",
    "total_cost": "total weighted gate cost C_total of the run (or schedule)",
    "ECS": "expected cost to the first verified hit",
    "RAQC": "resource-adjusted query cost C_total / P",
    "cx_total": "total CX count of the run",
}
ZERO_FLAG_COLUMNS = ["excluded_zero_match"]
EFFECTIVE_M_COLUMNS = ["M_eff", "M_effective", "M_after_missingness", "M_observed"]
CI_TYPES = ["naive", "cell", "query", "shared"]
CI_DESCRIPTIONS = {
    "naive": "pairs resampled independently",
    "cell": "cells (dataset, query, seed, N) resampled",
    "query": "(dataset, query) clusters resampled",
    "shared": "query clusters resampled; each hand-written query shared by both datasets is one cluster",
}

# Table 8 (tab:paired) of the first revision, IEEE ACCESS PAPER/access_revised.tex.
# Values: (mean, ci_low, ci_high, median); "raqc_median" and "p_success" as printed.
PUBLISHED_TABLE8 = {
    ("CARE-QSearch-adaptive", "standard_grover"): {
        "success": (0.038, 0.035, 0.042, 0.027), "total_cost": (7492, 7316, 7662, 6335),
        "raqc_median": 7210, "p_success": "<1e-278"},
    ("CARE-Fuse", "standard_grover"): {
        "success": (-0.079, -0.082, -0.076, -0.021), "total_cost": (-893, -925, -862, -526),
        "raqc_median": -543, "p_success": "<1e-300"},
    ("CARE-Fuse-95", "standard_grover"): {
        "success": (0.006, 0.005, 0.007, 0.0), "total_cost": (-288, -310, -267, -152),
        "raqc_median": -161, "p_success": "3e-21"},
    ("CARE-QSearch-adaptive", "standard_grover_exact"): {
        "success": (0.035, 0.031, 0.038, 0.027), "total_cost": (7523, 7354, 7695, 6382),
        "raqc_median": 7248, "p_success": "<1e-271"},
    ("CARE-Fuse", "standard_grover_exact"): {
        "success": (-0.083, -0.086, -0.080, -0.020), "total_cost": (-862, -892, -831, -119),
        "raqc_median": -128, "p_success": "<1e-300"},
    ("CARE-Fuse-95", "standard_grover_exact"): {
        "success": (0.002, 0.002, 0.003, 0.0), "total_cost": (-257, -278, -235, -109),
        "raqc_median": -117, "p_success": "1e-3"},
}
HEADLINE_TREATMENTS = ["CARE-QSearch-adaptive", "CARE-Fuse", "CARE-Fuse-95"]


# ----------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[cluster_stats {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _is_volatile(col: str) -> bool:
    """Run identifiers and wall-clock timings: excluded when looking for repeated rows."""
    return col in ID_COLUMNS or "time" in col.lower()


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


def holm_adjust(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values: p_(i)^adj = max_{j<=i} min(1, (m - j + 1) p_(j))."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    adj = np.full(m, np.nan)
    if m == 0:
        return adj
    order = np.argsort(p, kind="mergesort")
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def sign_test(cluster_means: np.ndarray, tol: float) -> dict:
    cm = np.asarray(cluster_means, dtype=float)
    cm = cm[np.isfinite(cm)]
    pos = int((cm > tol).sum())
    neg = int((cm < -tol).sum())
    zero = int(len(cm) - pos - neg)
    p = 1.0 if pos + neg == 0 else float(stats.binomtest(pos, pos + neg, 0.5, alternative="two-sided").pvalue)
    return {"n_clusters": int(len(cm)), "n_pos": pos, "n_neg": neg, "n_zero": zero, "p": p}


def cluster_t_ci(values: np.ndarray, codes: np.ndarray, level: float = 0.95) -> tuple[float, float, int]:
    """Cluster-robust t interval for the pooled mean (ratio estimator, C/(C-1) correction)."""
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v)
    v, c = v[ok], np.asarray(codes)[ok]
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    _, c = np.unique(c, return_inverse=True)
    sums = np.bincount(c, weights=v)
    sizes = np.bincount(c).astype(float)
    g = len(sums)
    mean = sums.sum() / sizes.sum()
    if g < 2:
        return float("nan"), float("nan"), g
    resid = sums - mean * sizes
    var = g / (g - 1) * float((resid ** 2).sum()) / float(sizes.sum()) ** 2
    half = float(stats.t.ppf(0.5 + level / 2, g - 1)) * math.sqrt(var)
    return mean - half, mean + half, g


def canonical_conditions(text: str) -> str:
    parts = [p.strip() for p in str(text).split(" AND ") if p.strip()]
    return " AND ".join(sorted(parts))


# ----------------------------------------------------------------------------------------
# bootstrap engine
# ----------------------------------------------------------------------------------------
def _cluster_counts(rng: np.random.Generator, n_clusters: int, n_reps: int) -> np.ndarray:
    draws = rng.integers(0, n_clusters, size=(n_reps, n_clusters))
    flat = (draws + (np.arange(n_reps)[:, None] * n_clusters)).ravel()
    return np.bincount(flat, minlength=n_reps * n_clusters).reshape(n_reps, n_clusters).astype(np.int32)


def bootstrap_block(X: np.ndarray, codes: np.ndarray, B: int, seed: int = SEED,
                    max_elems: int = 3_000_000) -> tuple[np.ndarray, np.ndarray]:
    """Cluster bootstrap of the pooled mean and pooled median of every column of X.

    X: n x Q matrix of paired differences (NaN = pair absent for that column).
    codes: length-n cluster labels; clusters are drawn with replacement (C draws per
    replicate) and every pair of a drawn cluster enters with the cluster's multiplicity.
    With codes = arange(n) this is the ordinary pair bootstrap.
    Returns (mean_reps, median_reps), each B x Q. The median of a replicate equals
    numpy.median of the expanded resample (average of the two middle values when the
    resample size is even).
    """
    n, q_cols = X.shape
    _, codes = np.unique(np.asarray(codes), return_inverse=True)
    n_clusters = int(codes.max()) + 1 if n else 0
    mean_reps = np.full((B, q_cols), np.nan)
    med_reps = np.full((B, q_cols), np.nan)
    if n == 0 or q_cols == 0:
        return mean_reps, med_reps
    rng = np.random.default_rng(seed)
    valid = np.isfinite(X)
    X0 = np.where(valid, X, 0.0)
    Vf = valid.astype(np.float64)
    orders, sorted_vals, constant = [], [], []
    for j in range(q_cols):
        idx = np.flatnonzero(valid[:, j])
        v = X[idx, j]
        o = np.argsort(v, kind="mergesort")
        orders.append(idx[o])
        sorted_vals.append(v[o])
        constant.append(bool(len(v) > 0 and v[0] == v[-1]) if len(v) else True)
    chunk = int(max(1, min(B, max_elems // max(n, n_clusters, 1))))
    start = 0
    while start < B:
        bb = min(chunk, B - start)
        counts = _cluster_counts(rng, n_clusters, bb)
        W = counts[:, codes]  # bb x n, int32
        Wf = W.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_reps[start:start + bb] = (Wf @ X0) / (Wf @ Vf)
        del Wf
        for j in range(q_cols):
            sv = sorted_vals[j]
            if len(sv) == 0:
                continue
            if constant[j]:
                tot = W[:, orders[j]].sum(axis=1)
                med_reps[start:start + bb, j] = np.where(tot > 0, sv[0], np.nan)
                continue
            cw = np.cumsum(W[:, orders[j]], axis=1, dtype=np.int64)
            tot = cw[:, -1]
            r1 = (tot + 1) // 2
            r2 = tot // 2 + 1
            j1 = np.minimum((cw < r1[:, None]).sum(axis=1), len(sv) - 1)
            j2 = np.minimum((cw < r2[:, None]).sum(axis=1), len(sv) - 1)
            med = 0.5 * (sv[j1] + sv[j2])
            med[tot == 0] = np.nan
            med_reps[start:start + bb, j] = med
        start += bb
    return mean_reps, med_reps


def percentile_ci(reps: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    lo_q, hi_q = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    with np.errstate(invalid="ignore"):
        lo = np.nanpercentile(reps, lo_q, axis=0) if reps.size else np.array([])
        hi = np.nanpercentile(reps, hi_q, axis=0) if reps.size else np.array([])
    return lo, hi


# ----------------------------------------------------------------------------------------
# loading and cleaning
# ----------------------------------------------------------------------------------------
def expand_paths(items: list[str]) -> list[Path]:
    out: list[Path] = []
    for it in items:
        if any(ch in it for ch in "*?["):
            out.extend(Path(p) for p in sorted(glob.glob(it)))
        else:
            out.append(Path(it))
    missing = [str(p) for p in out if not p.exists()]
    if missing:
        raise FileNotFoundError(f"raw result file(s) not found: {missing}")
    if not out:
        raise FileNotFoundError(f"no raw result files match {items}")
    return out


def _needed_columns(columns) -> list[str]:
    want = set(CELL_KEYS + SETTING_KEYS + ["method", "K", "M", "conditions", REGIME_COL, "candidate_set_size"]
               + ZERO_FLAG_COLUMNS + EFFECTIVE_M_COLUMNS + EXTRA_SETTING_COLUMNS)
    for cands in METRIC_SOURCES.values():
        want.update(cands)
    if "candidate_set_size" not in columns:
        want.add("marked_indices")
    return [c for c in columns if c in want]


def read_raw(paths: list[Path]) -> tuple[pd.DataFrame, list[dict]]:
    """Read raw files as text, hash rows for duplicate detection, keep the needed columns."""
    frames, info = [], []
    for i, path in enumerate(paths):
        df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
        cols = sorted(df.columns)
        stable = [c for c in cols if not _is_volatile(c)]
        content = [c for c in stable if c != POLICY_COL]
        keep = df[_needed_columns(df.columns)].copy()
        keep["_file"] = i
        keep["_row"] = np.arange(len(df))
        keep["_full_hash"] = pd.util.hash_pandas_object(df[cols], index=False).to_numpy()
        keep["_stable_hash"] = pd.util.hash_pandas_object(df[stable], index=False).to_numpy()
        keep["_content_hash"] = pd.util.hash_pandas_object(df[content], index=False).to_numpy()
        v3_cols = sorted({"info_regime", "ECS", "total_cx", "excluded_zero_match"} & set(df.columns))
        info.append({"path": str(path), "rows": int(len(df)), "columns": int(len(df.columns)),
                     "format": "v3" if v3_cols else "first-submission", "v3_columns_present": v3_cols,
                     "volatile_columns_ignored_for_repeats": [c for c in cols if _is_volatile(c)]})
        frames.append(keep)
        del df
    raw = pd.concat(frames, ignore_index=True, sort=False)
    return raw, info


def normalise(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Typed key columns, arm labels, coalesced canonical metrics, zero-match flags."""
    df = raw
    notes: dict = {}
    for c in ["dataset", "query_id", "method", "noise_level", POLICY_COL, REGIME_COL, "conditions"]:
        if c not in df:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str).str.strip()
    for c in ["seed", "N", "shots"]:
        if c not in df:
            df[c] = "-1"
        df[c] = _num(df[c]).fillna(-1).round().astype(np.int64)
    df["missingness"] = _num(df["missingness"]).fillna(0.0).round(6) if "missingness" in df else 0.0
    df["K"] = _num(df["K"]) if "K" in df else np.nan
    df["M"] = _num(df["M"]) if "M" in df else np.nan
    has_regime = bool((df[REGIME_COL] != "").any())
    df["arm"] = np.where(df[REGIME_COL] != "", df["method"] + "@" + df[REGIME_COL], df["method"])
    df["is_classical"] = df["method"].str.startswith("classical")
    # canonical metrics, row-wise coalesced
    sources = {}
    for metric, cands in METRIC_SOURCES.items():
        present = [c for c in cands if c in df.columns]
        if not present:
            continue
        val = pd.Series(np.nan, index=df.index, dtype=float)
        used = []
        for c in present:
            x = _num(df[c])
            fill = val.isna() & x.notna()
            if fill.any():
                val = val.where(~fill, x)
                used.append(c)
        if val.notna().any():
            df[metric] = val.astype(float)
            sources[metric] = used
    notes["metric_sources"] = sources
    # zero-match flags (M = 0 after missingness)
    flag = pd.Series(False, index=df.index)
    rules = []
    for c in ZERO_FLAG_COLUMNS:
        if c in df.columns:
            s = df[c].fillna("").astype(str).str.strip().str.lower()
            flag |= s.isin(["1", "true", "yes", "1.0"])
            rules.append(f"{c} is true")
    for c in EFFECTIVE_M_COLUMNS:
        if c in df.columns:
            flag |= _num(df[c]) == 0
            rules.append(f"{c} == 0")
    if "candidate_set_size" in df.columns:
        cand = _num(df["candidate_set_size"])
        no_rule_rows = pd.Series(True, index=df.index)
        for c in ZERO_FLAG_COLUMNS + EFFECTIVE_M_COLUMNS:
            if c in df.columns:
                no_rule_rows &= df[c].fillna("").astype(str).str.strip() == ""
        flag |= no_rule_rows & ~df["is_classical"] & (cand == 0)
        rules.append("quantum rows without a v3 flag and candidate_set_size == 0 (empty oracle marked set)")
    elif "marked_indices" in df.columns:
        mi = df["marked_indices"].fillna("").astype(str).str.strip()
        flag |= ~df["is_classical"] & mi.isin(["", "[]"])
        rules.append("quantum rows with an empty marked_indices list")
    df["zero_match"] = flag.to_numpy()
    notes["zero_match_rules"] = rules
    notes["has_info_regime"] = has_regime
    return df, notes


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicates, timing-only repeats and policy-redundant repeats (strict kept)."""
    df = df.sort_values(["_file", "_row"], kind="stable").reset_index(drop=True)
    exact = df.duplicated("_full_hash", keep="first").to_numpy()
    rerun = (~exact) & df.duplicated("_stable_hash", keep="first").to_numpy()
    rest_idx = np.flatnonzero(~exact & ~rerun)
    rest = df.iloc[rest_idx]
    pol_rank = np.where(rest[POLICY_COL].to_numpy() == "strict", 0, 1)
    order = np.lexsort((rest["_row"].to_numpy(), rest["_file"].to_numpy(), pol_rank))
    dup_sorted = rest.iloc[order].duplicated("_content_hash", keep="first").to_numpy()
    policy = np.zeros(len(df), dtype=bool)
    policy[rest_idx[order[dup_sorted]]] = True
    kind = np.where(exact, "exact", np.where(rerun, "timing_only", np.where(policy, "policy_redundant", "kept")))
    df["dup_kind"] = kind
    n = len(df)
    fam = np.where(df["is_classical"], "classical", "quantum")
    counts = {"rows_read": int(n)}
    for k in ["exact", "timing_only", "policy_redundant"]:
        counts[f"{k}_duplicates"] = int((kind == k).sum())
    dropped = kind != "kept"
    counts["duplicates_total"] = int(dropped.sum())
    counts["duplicates_share_of_rows"] = float(dropped.mean()) if n else float("nan")
    for f in ["quantum", "classical"]:
        m = fam == f
        counts[f"{f}_rows_read"] = int(m.sum())
        counts[f"{f}_duplicates"] = int((dropped & m).sum())
        counts[f"{f}_duplicates_share"] = float((dropped & m).sum() / m.sum()) if m.sum() else float("nan")
    pr = df[kind == "policy_redundant"]
    counts["policy_redundant_by_missingness"] = {str(k): int(v) for k, v in pr.groupby("missingness").size().items()}
    counts["rows_after_dedup"] = int((~dropped).sum())
    return df[~dropped].copy(), counts


# ----------------------------------------------------------------------------------------
# pairing
# ----------------------------------------------------------------------------------------
def resolve_key(df: pd.DataFrame) -> tuple[list[str], dict]:
    key = CELL_KEYS + SETTING_KEYS
    note = {"collisions_before_extension": int(df.duplicated(key + ["arm"]).sum())}
    if note["collisions_before_extension"]:
        for c in EXTRA_SETTING_COLUMNS:
            if c in df.columns and df[c].nunique(dropna=False) > 1:
                df[c] = df[c].fillna("").astype(str)
                key = key + [c]
                if not df.duplicated(key + ["arm"]).any():
                    break
    note["key"] = key
    note["collisions_after_extension"] = int(df.duplicated(key + ["arm"]).sum())
    if note["collisions_after_extension"]:
        note["warning"] = "rows still collide on the pairing key; colliding rows are averaged"
    return key, note


def resolve_comparisons(arms: list[str], baselines: list[str], has_regime: bool) -> tuple[list[tuple[str, str]], list[str]]:
    method_of = {a: a.split("@", 1)[0] for a in arms}
    regime_of = {a: (a.split("@", 1)[1] if "@" in a else "") for a in arms}
    comps: list[tuple[str, str]] = []
    problems = []
    for spec in baselines:
        if "@" in spec:
            base_arms = [spec] if spec in arms else []
        else:
            base_arms = [a for a in arms if method_of[a] == spec]
        if not base_arms:
            problems.append(f"baseline {spec!r} not found in the data")
            continue
        base_methods = {method_of[b] for b in base_arms}
        for t in arms:
            if t in base_arms or method_of[t].startswith("classical"):
                continue
            if "@" in spec:
                targets = base_arms
            else:
                same = [b for b in base_arms if regime_of[b] == regime_of[t]]
                targets = same if same else base_arms
            for b in targets:
                if method_of[t] in base_methods and regime_of[t] == regime_of[b]:
                    continue
                if (t, b) not in comps:
                    comps.append((t, b))
    return comps, problems


# ----------------------------------------------------------------------------------------
# main analysis
# ----------------------------------------------------------------------------------------
def analyse(df_clean: pd.DataFrame, baselines: list[str], metrics: list[str], B: int, strata_groups: list[str],
            has_regime: bool, treatments: list[str] | None = None) -> dict:
    key, key_note = resolve_key(df_clean)
    zero_rows = df_clean[df_clean["zero_match"]]
    zero_by_arm = zero_rows.groupby("arm").size().to_dict()
    zero_keys = zero_rows[key].drop_duplicates()
    use = df_clean[~df_clean["zero_match"]]
    # cell attributes: K and M of the cell before missingness
    cell_attr = (use.sort_values("missingness").groupby(CELL_KEYS, sort=False)
                 .agg(K=("K", "first"), M_cell=("M", "first"), conditions=("conditions", "first")).reset_index())
    arms = sorted(use["arm"].unique())
    comps, problems = resolve_comparisons(arms, baselines, has_regime)
    if treatments:
        comps = [(t, b) for t, b in comps if t in treatments or t.split("@", 1)[0] in treatments]
    wide = {}
    grouped = use.groupby(key + ["arm"], sort=True)
    for m in metrics:
        wide[m] = grouped[m].mean().unstack("arm")
    present = grouped.size().unstack("arm").notna()
    keys_index = present.index
    keys_df = keys_index.to_frame(index=False)
    keys_df = keys_df.merge(cell_attr, on=CELL_KEYS, how="left")
    keys_df["MN"] = keys_df["M_cell"] / keys_df["N"]
    keys_df["cell_id"] = keys_df[CELL_KEYS].astype(str).agg("|".join, axis=1)
    keys_df["query_cluster"] = keys_df["dataset"] + "|" + keys_df["query_id"]
    canon = keys_df["conditions"].fillna("").map(canonical_conditions)
    ds_per_canon = keys_df.assign(_c=canon).groupby("_c")["dataset"].nunique()
    shared_canon = set(ds_per_canon[(ds_per_canon > 1) & (ds_per_canon.index != "")].index)
    keys_df["shared_cluster"] = np.where(canon.isin(shared_canon), "shared|" + canon, keys_df["query_cluster"])
    design = {
        "pairing_key": key, "key_note": key_note,
        "n_keys": int(len(keys_df)), "n_cells": int(keys_df["cell_id"].nunique()),
        "n_query_clusters": int(keys_df["query_cluster"].nunique()),
        "n_shared_clusters": int(keys_df["shared_cluster"].nunique()),
        "shared_queries": sorted(shared_canon),
        "arms": arms, "comparisons": [f"{t} vs {b}" for t, b in comps], "problems": problems,
        "zero_match_rows_after_dedup": int(len(zero_rows)),
        "zero_match_rows_by_arm": {k: int(v) for k, v in zero_by_arm.items()},
        "zero_match_settings": int(len(zero_keys)),
        "zero_match_cells": int(zero_keys[CELL_KEYS].drop_duplicates().shape[0]) if len(zero_keys) else 0,
    }
    # difference matrix, grouped by baseline arm (shared universes share bootstrap draws)
    by_base: dict[str, list[str]] = {}
    for t, b in comps:
        by_base.setdefault(b, []).append(t)
    universes: dict[tuple, dict] = {}
    for b, ts in by_base.items():
        mask = present[b].to_numpy()
        sig = tuple(np.flatnonzero(mask)[:50]) + (int(mask.sum()), hash(mask.tobytes()))
        universes.setdefault(sig, {"mask": mask, "columns": []})
        for t in ts:
            for m in metrics:
                if t not in wide[m].columns or b not in wide[m].columns:
                    continue
                d = (wide[m][t] - wide[m][b]).to_numpy()
                if not np.isfinite(d[mask]).any():
                    continue
                universes[sig]["columns"].append((t, b, m, d))
    strata_defs = [("all", None)]
    if "mn" in strata_groups:
        strata_defs += [("M/N<1/4", "lt"), ("M/N>=1/4", "ge")]
    if "k" in strata_groups:
        for k in sorted(keys_df["K"].dropna().unique()):
            strata_defs.append((f"K={int(k)}", float(k)))
    effects = []
    cell_tables, query_tables = [], []
    classification = {}
    for sig, uni in universes.items():
        mask = uni["mask"]
        cols = uni["columns"]
        if not cols:
            continue
        kd = keys_df[mask].reset_index(drop=True)
        Xall = np.column_stack([c[3][mask] for c in cols])
        # aggregated tables and determinism classification (whole universe)
        for j, (t, b, m, _) in enumerate(cols):
            d = Xall[:, j]
            ok = np.isfinite(d)
            sub = kd[ok].assign(diff=d[ok])
            scale = max(1.0, float(np.nanmax(np.abs(d)))) if ok.any() else 1.0
            tol = 1e-9 * scale
            cell_range = sub.groupby("cell_id")["diff"].agg(lambda x: float(x.max() - x.min()))
            noshot = [c for c in key if c not in ("shots",)]
            g = sub.groupby(noshot)
            shot_groups = g["shots"].nunique()
            shot_range = g["diff"].agg(lambda x: float(x.max() - x.min()))
            multi = shot_groups > 1
            varies_shots = bool((shot_range[multi] > tol).any()) if multi.any() else False
            classification[(t, b, m)] = {
                "deterministic": not varies_shots,
                "varies_with_shots": varies_shots,
                "settings_with_several_shot_counts": int(multi.sum()),
                "cells": int(len(cell_range)),
                "cells_with_within_cell_variation": int((cell_range > tol).sum()),
                "share_cells_constant": float((cell_range <= tol).mean()) if len(cell_range) else float("nan"),
            }
            ca = sub.groupby(["cell_id"] + CELL_KEYS, sort=True).agg(
                n_pairs=("diff", "size"), mean_diff=("diff", "mean"), min_diff=("diff", "min"),
                max_diff=("diff", "max"), K=("K", "first"), M_cell=("M_cell", "first")).reset_index()
            ca.insert(0, "metric", m)
            ca.insert(0, "baseline", b)
            ca.insert(0, "treatment", t)
            cell_tables.append(ca.drop(columns=["cell_id"]))
            qa = sub.groupby(["query_cluster", "dataset", "query_id"], sort=True).agg(
                n_pairs=("diff", "size"), n_cells=("cell_id", "nunique"), mean_diff=("diff", "mean"),
                median_diff=("diff", "median"), K=("K", "first"), shared_cluster=("shared_cluster", "first")).reset_index()
            qa.insert(0, "metric", m)
            qa.insert(0, "baseline", b)
            qa.insert(0, "treatment", t)
            query_tables.append(qa.drop(columns=["query_cluster"]))
        for s_name, s_rule in strata_defs:
            if s_rule is None:
                smask = np.ones(len(kd), dtype=bool)
            elif s_rule == "lt":
                smask = (kd["MN"] < 0.25).to_numpy()
            elif s_rule == "ge":
                smask = (kd["MN"] >= 0.25).to_numpy()
            else:
                smask = (kd["K"] == s_rule).to_numpy()
            if not smask.any():
                continue
            ks = kd[smask].reset_index(drop=True)
            X = Xall[smask]
            code_sets = {
                "naive": np.arange(len(ks)),
                "cell": ks["cell_id"].to_numpy(),
                "query": ks["query_cluster"].to_numpy(),
                "shared": ks["shared_cluster"].to_numpy(),
            }
            t0 = time.time()
            res = {}
            for ci_type in CI_TYPES:
                mreps, dreps = bootstrap_block(X, code_sets[ci_type], B)
                res[ci_type] = (percentile_ci(mreps), percentile_ci(dreps))
            log(f"stratum {s_name}: {len(ks)} pairs x {X.shape[1]} columns bootstrapped in {time.time() - t0:.1f}s")
            for j, (t, b, m, _) in enumerate(cols):
                d = X[:, j]
                ok = np.isfinite(d)
                if not ok.any():
                    continue
                dv = d[ok]
                row = {
                    "treatment": t, "baseline": b, "comparison": f"{t} vs {b}", "metric": m, "stratum": s_name,
                    "n_pairs": int(ok.sum()), "n_cells": int(ks.loc[ok, "cell_id"].nunique()),
                    "n_query_clusters": int(ks.loc[ok, "query_cluster"].nunique()),
                    "n_shared_clusters": int(ks.loc[ok, "shared_cluster"].nunique()),
                    "mean": float(dv.mean()), "median": float(np.median(dv)),
                    "share_pairs_negative": float((dv < 0).mean()), "share_pairs_positive": float((dv > 0).mean()),
                }
                for ci_type in CI_TYPES:
                    (mlo, mhi), (dlo, dhi) = res[ci_type]
                    row[f"mean_{ci_type}_lo"], row[f"mean_{ci_type}_hi"] = float(mlo[j]), float(mhi[j])
                    row[f"median_{ci_type}_lo"], row[f"median_{ci_type}_hi"] = float(dlo[j]), float(dhi[j])
                for lvl, col in (("query", "query_cluster"), ("shared", "shared_cluster")):
                    lo, hi, g = cluster_t_ci(dv, ks.loc[ok, col].to_numpy())
                    row[f"mean_{lvl}_t_lo"], row[f"mean_{lvl}_t_hi"] = lo, hi
                nw = row["mean_naive_hi"] - row["mean_naive_lo"]
                row["width_ratio_query_vs_naive"] = (row["mean_query_hi"] - row["mean_query_lo"]) / nw if nw > 0 else float("nan")
                cls = classification[(t, b, m)]
                row["deterministic"] = cls["deterministic"]
                scale = max(1.0, float(np.abs(dv).max()))
                for lvl, col in (("query", "query_cluster"), ("shared", "shared_cluster")):
                    cm = pd.Series(dv).groupby(ks.loc[ok, col].to_numpy()).mean().to_numpy()
                    st = sign_test(cm, 1e-12 * scale)
                    row[f"{lvl}_clusters_neg"], row[f"{lvl}_clusters_pos"], row[f"{lvl}_clusters_zero"] = st["n_neg"], st["n_pos"], st["n_zero"]
                    testable = (not cls["deterministic"]) and st["n_clusters"] >= MIN_CLUSTERS_FOR_TEST and not s_name.startswith("K=")
                    row[f"sign_p_{lvl}"] = st["p"] if testable else float("nan")
                effects.append(row)
    eff = pd.DataFrame(effects)
    # Holm over the reported family (finite sign-test p-values), separately per clustering
    for lvl in ("query", "shared"):
        col = f"sign_p_{lvl}"
        eff[f"holm_p_{lvl}"] = np.nan
        eff[f"holm_reject_{lvl}"] = False
        if col in eff:
            fin = eff[col].notna()
            if fin.any():
                adj = holm_adjust(eff.loc[fin, col].to_numpy())
                eff.loc[fin, f"holm_p_{lvl}"] = adj
                eff.loc[fin, f"holm_reject_{lvl}"] = adj <= ALPHA
    design["holm_family_size_query"] = int(eff["sign_p_query"].notna().sum()) if "sign_p_query" in eff else 0
    design["holm_family_size_shared"] = int(eff["sign_p_shared"].notna().sum()) if "sign_p_shared" in eff else 0
    return {
        "design": design,
        "effects": eff,
        "cells": pd.concat(cell_tables, ignore_index=True) if cell_tables else pd.DataFrame(),
        "queries": pd.concat(query_tables, ignore_index=True) if query_tables else pd.DataFrame(),
        "classification": {f"{t} vs {b} | {m}": v for (t, b, m), v in classification.items()},
        "pairs_per_comparison": eff[eff["stratum"] == "all"].groupby("comparison")["n_pairs"].max().to_dict() if len(eff) else {},
    }


# ----------------------------------------------------------------------------------------
# first-submission procedure (6,240 policy-averaged pairs) and the published table
# ----------------------------------------------------------------------------------------
def replicate_published(df_all: pd.DataFrame, B: int) -> dict:
    """Repeat the first submission's procedure: pairs averaged over the missing-value policy,
    no duplicate or M = 0 removal, Wilcoxon signed-rank test, pair bootstrap of the mean with
    default_rng(20261204) consumed in the original order."""
    methods = ["standard_grover", "standard_grover_exact", "CARE-QSearch-adaptive", "CARE-Fuse",
               "CARE-Fuse-95", "CARE-QSearch-oracle-M"]
    q = df_all[df_all["method"].isin(methods)]
    if not {"standard_grover", "CARE-Fuse-95"}.issubset(set(q["method"])):
        return {}
    rng = np.random.default_rng(PUBLISHED_SEED)
    metric_map = {"success_probability": "success", "total_resource_cost": "total_cost", "RAQC": "RAQC"}
    pivots = {}
    for raw_name, canon in metric_map.items():
        if canon in q:
            pivots[raw_name] = q.pivot_table(index=PUBLISHED_PAIR_KEYS, columns="method", values=canon, aggfunc="mean")

    def boot_ci(d: np.ndarray) -> tuple[float, float]:
        n = len(d)
        means = np.empty(B)
        step = max(1, 2_000_000 // max(n, 1))
        for s in range(0, B, step):
            bb = min(step, B - s)
            idx = rng.integers(0, n, size=(bb, n))
            means[s:s + bb] = d[idx].mean(axis=1)
        return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

    out = {}
    pairs = [(t, b) for b in ["standard_grover", "standard_grover_exact"]
             for t in ["CARE-QSearch-adaptive", "CARE-Fuse", "CARE-Fuse-95", "CARE-QSearch-oracle-M"]]
    pairs.append(("standard_grover_exact", "standard_grover"))
    for t, b in pairs:
        res = {}
        for raw_name in ["success_probability", "total_resource_cost", "RAQC"]:
            pv = pivots.get(raw_name)
            if pv is None or t not in pv or b not in pv:
                continue
            p = pv[[b, t]].dropna()
            d = (p[t] - p[b]).to_numpy()
            try:
                pval = float(stats.wilcoxon(p[t], p[b]).pvalue) if not np.allclose(d, 0) else float("nan")
            except ValueError:
                pval = float("nan")
            lo, hi = boot_ci(d)
            res[metric_map[raw_name]] = {"n_pairs": int(len(d)), "mean": float(d.mean()), "median": float(np.median(d)),
                                         "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": pval}
        if res:
            out[f"{t} vs {b}"] = res
    return out


def published_comparison(effects: pd.DataFrame, replication: dict) -> pd.DataFrame:
    rows = []
    allstr = effects[effects["stratum"] == "all"]
    for (t, b), pub in PUBLISHED_TABLE8.items():
        comp = f"{t} vs {b}"
        for metric, stat in [("success", "mean"), ("success", "median"), ("total_cost", "mean"),
                             ("total_cost", "median"), ("RAQC", "median")]:
            if metric == "RAQC":
                p_est, p_lo, p_hi = pub["raqc_median"], None, None
            else:
                mean, lo, hi, med = pub[metric]
                p_est, p_lo, p_hi = (mean, lo, hi) if stat == "mean" else (med, None, None)
            row = {"comparison": comp, "metric": metric, "statistic": stat,
                   "published_estimate": p_est, "published_ci_lo": p_lo, "published_ci_hi": p_hi,
                   "published_n_pairs": 6240,
                   "published_p": pub["p_success"] if (metric == "success" and stat == "mean") else ""}
            rep = replication.get(comp, {}).get(metric)
            if rep:
                row["replicated_estimate"] = rep["mean"] if stat == "mean" else rep["median"]
                row["replicated_ci_lo"] = rep["ci_lo"] if stat == "mean" else None
                row["replicated_ci_hi"] = rep["ci_hi"] if stat == "mean" else None
                row["replicated_wilcoxon_p"] = rep["wilcoxon_p"] if (metric == "success" and stat == "mean") else None
            e = allstr[(allstr["comparison"] == comp) & (allstr["metric"] == metric)]
            if len(e):
                e = e.iloc[0]
                row["clean_n_pairs"] = int(e["n_pairs"])
                row["clean_n_cells"] = int(e["n_cells"])
                row["clean_n_query_clusters"] = int(e["n_query_clusters"])
                row["clean_estimate"] = e[stat]
                for ci_type in CI_TYPES:
                    row[f"{ci_type}_ci_lo"] = e[f"{stat}_{ci_type}_lo"]
                    row[f"{ci_type}_ci_hi"] = e[f"{stat}_{ci_type}_hi"]
                if stat == "mean":
                    row["query_t_ci_lo"], row["query_t_ci_hi"] = e["mean_query_t_lo"], e["mean_query_t_hi"]
                nw = row["naive_ci_hi"] - row["naive_ci_lo"]
                row["width_ratio_query_vs_naive"] = (row["query_ci_hi"] - row["query_ci_lo"]) / nw if nw > 0 else None
                row["deterministic_metric"] = bool(e["deterministic"])
                row["query_clusters_neg"], row["query_clusters_pos"] = int(e["query_clusters_neg"]), int(e["query_clusters_pos"])
                row["sign_test_p_query"] = e["sign_p_query"]
                row["holm_p_query"] = e["holm_p_query"]
                row["sign_test_p_shared"] = e["sign_p_shared"]
                row["holm_p_shared"] = e["holm_p_shared"]
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------
# reporting
# ----------------------------------------------------------------------------------------
def _fmt(x, digits: int) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:+.{digits}f}" if digits else f"{x:+.0f}"


def _digits(metric: str) -> int:
    return 3 if metric == "success" else 0


def headline_rows(effects: pd.DataFrame) -> list[dict]:
    rows = []
    e = effects[effects["stratum"] == "all"]
    for b in ["standard_grover", "standard_grover_exact"]:
        for t in HEADLINE_TREATMENTS:
            for m in ["success", "total_cost", "ECS", "RAQC", "cx_total"]:
                r = e[(e["treatment"] == t) & (e["baseline"] == b) & (e["metric"] == m)]
                if not len(r):
                    continue
                r = r.iloc[0]
                rows.append({
                    "comparison": f"{t} vs {b}", "metric": m, "n_pairs": int(r["n_pairs"]),
                    "mean": r["mean"], "median": r["median"],
                    **{f"mean_{c}_ci": [r[f"mean_{c}_lo"], r[f"mean_{c}_hi"]] for c in CI_TYPES},
                    **{f"median_{c}_ci": [r[f"median_{c}_lo"], r[f"median_{c}_hi"]] for c in CI_TYPES},
                    "deterministic": bool(r["deterministic"]),
                    "query_clusters_neg_pos": [int(r["query_clusters_neg"]), int(r["query_clusters_pos"])],
                    "sign_p_query": r["sign_p_query"], "holm_p_query": r["holm_p_query"],
                    "sign_p_shared": r["sign_p_shared"], "holm_p_shared": r["holm_p_shared"],
                })
    return rows


def write_markdown(path: Path, title: str, effects: pd.DataFrame, design: dict, cleaning: dict) -> None:
    e = effects[effects["stratum"] == "all"].copy()
    lines = [f"# {title}", "",
             f"Rows read: {cleaning.get('rows_read')}; duplicates removed: {cleaning.get('duplicates_total')} "
             f"({100 * cleaning.get('duplicates_share_of_rows', float('nan')):.1f}%); rows with an empty marked set "
             f"(M = 0) excluded after de-duplication: {design.get('zero_match_rows_after_dedup')}.",
             f"Pairs are matched on {', '.join(design['pairing_key'])}. Clusters: {design['n_cells']} cells, "
             f"{design['n_query_clusters']} (dataset, query) clusters, {design['n_shared_clusters']} clusters when each "
             "shared hand-written query is one cluster.", "",
             "| comparison | metric | pairs | mean | naive CI | cell CI | query CI | shared CI | median | query CI (median) | sign p (Holm) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = {t: i for i, t in enumerate(HEADLINE_TREATMENTS)}
    e["_o"] = e["treatment"].map(lambda x: order.get(x, 99))
    for _, r in e.sort_values(["baseline", "_o", "treatment", "metric"]).iterrows():
        dg = _digits(r["metric"])

        def ci(a, b):
            return f"[{_fmt(a, dg)}, {_fmt(b, dg)}]"
        p = "deterministic" if r["deterministic"] else (
            f"{r['sign_p_query']:.2g} ({r['holm_p_query']:.2g})" if pd.notna(r["sign_p_query"]) else "n/a")
        lines.append(f"| {r['comparison']} | {r['metric']} | {r['n_pairs']} | {_fmt(r['mean'], dg)} | "
                     f"{ci(r['mean_naive_lo'], r['mean_naive_hi'])} | {ci(r['mean_cell_lo'], r['mean_cell_hi'])} | "
                     f"{ci(r['mean_query_lo'], r['mean_query_hi'])} | {ci(r['mean_shared_lo'], r['mean_shared_hi'])} | "
                     f"{_fmt(r['median'], dg)} | {ci(r['median_query_lo'], r['median_query_hi'])} | {p} |")
    lines += ["", "CIs are percentile bootstrap 95% intervals (B as in the summary JSON). Sign tests use the "
              "(dataset, query) cluster means; Holm adjustment over all reported sign tests. Deterministic metrics "
              "(no change with the shot count) get no p-value."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(raw_paths: list[Path], baselines: list[str], out_dir: Path, prefix: str, quick: bool,
        compare_published: bool, metrics_arg: list[str] | None, strata_arg: str | None,
        treatments: list[str] | None = None) -> dict:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    B = B_QUICK if quick else B_FULL
    strata_groups = (strata_arg.split(",") if strata_arg else (["mn"] if quick else ["mn", "k"]))
    log(f"reading {len(raw_paths)} file(s)")
    raw, file_info = read_raw(raw_paths)
    df, notes = normalise(raw)
    del raw
    metrics = [m for m in (metrics_arg or list(METRIC_SOURCES)) if m in df.columns]
    log(f"{len(df)} rows; metrics {metrics}; arms {sorted(df['arm'].unique())}")
    replication = replicate_published(df, B) if compare_published else {}
    zero_before = int(df["zero_match"].sum())
    clean, cleaning = deduplicate(df)
    cleaning["zero_match_rows_before_dedup"] = zero_before
    del df
    log(f"duplicates removed: {cleaning['duplicates_total']} ({100 * cleaning['duplicates_share_of_rows']:.1f}%)")
    result = analyse(clean, baselines, metrics, B, strata_groups, notes["has_info_regime"], treatments)
    eff = result["effects"]
    files = {}
    p = out_dir / f"{prefix}_effects.csv"
    eff.to_csv(p, index=False)
    files["effects"] = p.name
    p = out_dir / f"{prefix}_cells.csv"
    result["cells"].to_csv(p, index=False)
    files["cells"] = p.name
    p = out_dir / f"{prefix}_queries.csv"
    result["queries"].to_csv(p, index=False)
    files["queries"] = p.name
    pub_table = None
    if compare_published:
        pub_table = published_comparison(eff, replication)
        p = out_dir / f"{prefix}_published_vs_cluster.csv"
        pub_table.to_csv(p, index=False)
        files["published_vs_cluster"] = p.name
    md = out_dir / f"{prefix}_headline.md"
    write_markdown(md, f"Paired effects with clustered confidence intervals ({prefix})", eff, result["design"], cleaning)
    files["headline_markdown"] = md.name
    summary = {
        "script": "analysis/cluster_stats.py",
        "inputs": file_info,
        "baselines": baselines,
        "treatments": treatments or "all quantum arms",
        "settings": {"bootstrap_resamples": B, "rng": f"numpy default_rng({SEED}) at the start of every resampling block",
                     "ci": "percentile 95%", "quick": quick, "strata": ["all"] + strata_groups,
                     "ci_types": CI_DESCRIPTIONS,
                     "sign_test": "exact two-sided binomial sign test on cluster mean differences; zero means dropped; "
                                  f"only for metrics that vary with the shot count and strata with >= {MIN_CLUSTERS_FOR_TEST} clusters (not K strata)",
                     "holm": "step-down over all reported sign tests; separate families for the (dataset, query) and the shared-query clustering",
                     "mn_stratum": "M = marked count of the cell before missingness"},
        "metric_sources": notes["metric_sources"],
        "metric_descriptions": {m: METRIC_DESCRIPTIONS[m] for m in metrics},
        "cleaning": cleaning,
        "zero_match_rules": notes["zero_match_rules"],
        "design": result["design"],
        "determinism": result["classification"],
        "headline": headline_rows(eff),
        "effects_all_strata": eff.to_dict(orient="records"),
        "files": files,
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    if compare_published:
        summary["published_procedure_replication"] = {
            "description": "first-submission procedure on the same raw rows: 6,240 pairs averaged over the "
                           "missing-value policy, no duplicate or M = 0 removal, Wilcoxon test, pair bootstrap "
                           f"(B = {B}, default_rng({PUBLISHED_SEED}) in the original call order)",
            "results": replication}
        summary["published_vs_cluster"] = pub_table.to_dict(orient="records") if pub_table is not None else []
    p = out_dir / f"{prefix}_summary.json"
    p.write_text(json.dumps(_jsonable(summary), indent=1), encoding="utf-8")
    log(f"wrote {', '.join(files.values())}, {p.name} to {out_dir} in {time.time() - t_start:.0f}s")
    return summary


# ----------------------------------------------------------------------------------------
# synthetic self-test
# ----------------------------------------------------------------------------------------
def make_synthetic(path: Path, seed: int = 7) -> dict:
    """Small benchmark-shaped data set with known structure: a deterministic cost difference
    with a query-level random effect, a success difference with shot noise, policy-redundant
    rows at missingness 0 and a few M = 0 settings."""
    rng = np.random.default_rng(seed)
    rows = []
    queries = [("d1", f"d1_Q{i}", i % 3 + 1, f"x > {i}") for i in range(6)] + \
              [("d2", f"d2_Q{i}", i % 3 + 1, f"x > {i}" if i < 3 else f"y > {i}") for i in range(6)]
    q_effect = {q[1]: rng.normal(-100, 60) for q in queries}
    expected_zero = 0
    for ds, qid, K, cond in queries:
        for s in (1, 2, 3):
            for N in (8, 16, 32):
                M = max(1, int(N * rng.uniform(0.05, 0.5)))
                base_cost = 50.0 * N
                for miss in (0.0, 0.2):
                    for pol in ("strict", "candidate-preserving"):
                        cand = M if miss == 0 else max(0, M - int(rng.integers(0, 2)))
                        if miss == 0 or pol == "candidate-preserving":
                            cand = M
                        zero = cand == 0
                        for shots in (128, 1024):
                            for method in ("standard_grover", "CARE-X", "CARE-Y"):
                                eff_cost = {"standard_grover": 0.0, "CARE-X": q_effect[qid], "CARE-Y": 0.0}[method]
                                p_true = 0.8 + (0.02 if method == "CARE-Y" else 0.0)
                                succ = 0.0 if zero else rng.binomial(shots, p_true) / shots
                                cost = base_cost + eff_cost + (5.0 * miss * N if method == "CARE-X" else 0.0)
                                if miss > 0 and pol == "candidate-preserving":
                                    cost += 1.0  # the two policies never coincide when values are missing

                                rows.append({"experiment_id": f"{len(rows):08x}", "dataset": ds, "seed": s, "N": N,
                                             "query_id": qid, "K": K, "M": M, "conditions": cond, "method": method,
                                             "shots": shots, "noise_level": "clean", "missingness": miss,
                                             "missing_policy": pol, "candidate_set_size": cand,
                                             "success_probability": succ, "total_resource_cost": cost,
                                             "RAQC": cost / max(p_true, 1e-12), "TotalCXCost": cost / 20,
                                             "runtime": rng.random()})
                                expected_zero += int(zero)
    df = pd.DataFrame(rows)
    # make policy-redundant rows at missingness 0 byte-identical apart from id/policy/runtime
    m0 = df["missingness"] == 0
    key = ["dataset", "seed", "N", "query_id", "method", "shots", "missingness"]
    first = df[m0 & (df["missing_policy"] == "strict")].set_index(key)["success_probability"]
    idx = df.index[m0 & (df["missing_policy"] == "candidate-preserving")]
    df.loc[idx, "success_probability"] = first.reindex(pd.MultiIndex.from_frame(df.loc[idx, key])).to_numpy()
    dup = df.iloc[:5].copy()  # five exact duplicate rows
    df = pd.concat([df, dup], ignore_index=True)
    df.to_csv(path, index=False)
    return {"rows": len(df), "exact_duplicates": 5, "policy_redundant": int(m0.sum() // 2),
            "zero_match_rows": int(expected_zero)}


def self_test(out_dir: Path, quick: bool) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "stats_selftest_synthetic_raw.csv"
    truth = make_synthetic(path)
    summary = run([path], ["standard_grover"], out_dir, "stats_selftest", quick=True,
                  compare_published=False, metrics_arg=None, strata_arg="mn")
    c = summary["cleaning"]
    eff = pd.DataFrame(summary["effects_all_strata"])
    checks = {
        "exact_duplicates_found": c["exact_duplicates"] == truth["exact_duplicates"],
        "policy_redundant_found": c["policy_redundant_duplicates"] == truth["policy_redundant"],
        "zero_match_rows_found": summary["design"]["zero_match_rows_after_dedup"] > 0,
        "holm_monotone": True,
        "cost_deterministic": bool(eff[(eff["metric"] == "total_cost")]["deterministic"].all()),
        "success_stochastic": not bool(eff[(eff["metric"] == "success")]["deterministic"].any()),
        "query_ci_wider_than_naive_for_cost": bool(
            eff[(eff["metric"] == "total_cost") & (eff["treatment"] == "CARE-X") & (eff["stratum"] == "all")]
            ["width_ratio_query_vs_naive"].iloc[0] > 2),
    }
    p = np.array([0.01, 0.04, 0.03, 0.005])
    adj = holm_adjust(p)
    checks["holm_monotone"] = bool(np.allclose(adj, [0.03, 0.06, 0.06, 0.02]))
    checks["holm_reference"] = bool(np.allclose(holm_adjust([0.01, 0.02, 0.03]), [0.03, 0.04, 0.04]))
    X = np.arange(10, dtype=float)[:, None]
    mr, dr = bootstrap_block(X, np.arange(10), 200)
    r2 = np.random.default_rng(SEED)
    cnt = _cluster_counts(r2, 10, 200)
    expanded = [np.repeat(np.arange(10.0), cnt[i]) for i in range(200)]
    checks["median_matches_numpy"] = bool(np.allclose(dr[:, 0], [np.median(e) for e in expanded]))
    checks["mean_matches_numpy"] = bool(np.allclose(mr[:, 0], [np.mean(e) for e in expanded]))
    res = {"truth": truth, "checks": checks, "all_passed": all(checks.values())}
    (out_dir / "stats_selftest_checks.json").write_text(json.dumps(_jsonable(res), indent=1), encoding="utf-8")
    log(f"self-test {'passed' if res['all_passed'] else 'FAILED'}: {checks}")
    return res


# ----------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", nargs="+", help="raw_results.csv file(s) or glob patterns; concatenated")
    ap.add_argument("--baseline", nargs="+", default=["standard_grover"],
                    help="baseline method(s); 'method@regime' selects one information regime")
    ap.add_argument("--out-prefix", default=None, help="output file prefix (default stats_run)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="output directory (default analysis/results)")
    ap.add_argument("--quick", action="store_true", help=f"B = {B_QUICK} and no K strata")
    ap.add_argument("--compare-published", action="store_true",
                    help="replicate the first submission's procedure and compare with Table 8 of the manuscript")
    ap.add_argument("--metrics", nargs="+", default=None, help=f"subset of {list(METRIC_SOURCES)}")
    ap.add_argument("--strata", default=None, help="comma list of stratum groups: mn,k (default mn,k; quick: mn)")
    ap.add_argument("--treatments", nargs="+", default=None,
                    help="restrict the compared arms (method or method@regime); default: every quantum arm")
    ap.add_argument("--self-test", action="store_true", help="run the synthetic self-test only")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    if args.self_test:
        return 0 if self_test(out_dir, args.quick)["all_passed"] else 1
    raw_items = args.raw
    if not raw_items:
        env = os.environ.get("CARE_RAW_RESULTS", "")
        if env:
            raw_items = [p for p in env.split(os.pathsep) if p]
        elif DEFAULT_RAW.exists():
            raw_items = [str(DEFAULT_RAW)]
    if not raw_items:
        log(f"no raw results given and {DEFAULT_RAW} does not exist; running the synthetic self-test")
        return 0 if self_test(out_dir, args.quick)["all_passed"] else 1
    paths = expand_paths(raw_items)
    run(paths, args.baseline, out_dir, args.out_prefix or "stats_run", args.quick, args.compare_published,
        args.metrics, args.strata, args.treatments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
