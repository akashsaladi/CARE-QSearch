from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .metrics import ci95


def _p_value_display(p: float) -> str:
    if pd.isna(p):
        return "n/a"
    if p == 0:
        return "p < 1e-300"
    return f"{p:.3e}"


def aggregate_results(raw: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "oracle_calls",
        "search_calls",
        "success_probability",
        "precision",
        "recall",
        "F1",
        "false_negative_rate",
        "clinical_loss",
        "oracle_depth",
        "total_depth",
        "CX_count",
        "TotalCXCost",
        "total_gate_count",
        "RAQC",
        "total_resource_cost",
        "resource_utility",
        "runtime",
        "oracle_construction_time",
    ]
    rows = []
    group_cols = ["dataset", "N", "K", "method"]
    for keys, g in raw.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys, strict=False))
        row["runs"] = len(g)
        for m in metrics:
            if m in g:
                vals = pd.to_numeric(g[m], errors="coerce").dropna()
                row[f"{m}_mean"] = vals.mean()
                row[f"{m}_std"] = vals.std(ddof=1)
                row[f"{m}_median"] = vals.median()
                row[f"{m}_iqr"] = vals.quantile(0.75) - vals.quantile(0.25)
                lo, hi = ci95(vals)
                row[f"{m}_ci95_low"] = lo
                row[f"{m}_ci95_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def paired_tests(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    base_cols = ["dataset", "seed", "N", "query_id", "shots", "noise_level", "missingness"]
    rows = []
    comparisons = [
        ("CARE-QSearch-adaptive", "standard_grover"),
        ("CARE-Fuse", "standard_grover"),
        ("CARE-Fuse-95", "standard_grover"),
        ("CARE-Fuse", "CARE-QSearch-adaptive"),
        ("CARE-Fuse-95", "CARE-Fuse"),
        ("CARE-Fuse-95", "CARE-QSearch-adaptive"),
    ]
    for metric in ["success_probability", "oracle_depth", "CX_count", "RAQC", "total_resource_cost", "resource_utility"]:
        pivot = raw.pivot_table(index=base_cols, columns="method", values=metric, aggfunc="mean")
        for treatment, baseline in comparisons:
            if {baseline, treatment}.issubset(pivot.columns):
                paired = pivot[[baseline, treatment]].dropna()
            else:
                continue
            if len(paired) >= 3:
                diff = paired[treatment] - paired[baseline]
                if np.allclose(diff, 0.0, equal_nan=True):
                    stat, p = 0.0, np.nan
                    test_note = "identical paired values; Wilcoxon not applicable"
                else:
                    try:
                        stat, p = stats.wilcoxon(paired[treatment], paired[baseline], zero_method="wilcox")
                        test_note = ""
                    except ValueError:
                        stat, p = np.nan, np.nan
                        test_note = "Wilcoxon not applicable"
                rows.append(
                    {
                        "comparison": f"{treatment} vs {baseline}",
                        "metric": metric,
                        "n_pairs": len(paired),
                        "treatment_mean": paired[treatment].mean(),
                        "baseline_mean": paired[baseline].mean(),
                        "mean_difference": diff.mean(),
                        "median_difference": diff.median(),
                        "wilcoxon_statistic": stat,
                        "p_value": p,
                        "p_value_display": _p_value_display(p),
                        "effect_size_rank_biserial_proxy": float(np.sign(diff).mean()),
                        "test_note": test_note,
                    }
                )
    out = pd.DataFrame(rows)
    if not out.empty:
        finite_p = out["p_value"].notna()
        order = out.loc[finite_p, "p_value"].rank(method="first")
        m = len(out)
        out["holm_alpha_0.05"] = np.nan
        out.loc[finite_p, "holm_alpha_0.05"] = 0.05 / (m - order + 1)
        out["holm_significant_0.05"] = False
        out.loc[finite_p, "holm_significant_0.05"] = (
            out.loc[finite_p, "p_value"] <= out.loc[finite_p, "holm_alpha_0.05"]
        )
    return out


# ---------------------------------------------------------------------------
# v3 profile: descriptive summaries with cluster-bootstrap intervals (no p-values:
# every v3 quantity is a deterministic function of the cell)
# ---------------------------------------------------------------------------

BOOT_SEED = 20261208
BOOT_B = 10_000
CLUSTER_COLS = ["dataset", "query_id"]
PAIR_KEYS = ["dataset", "query_id", "seed", "N", "noise_level", "missingness", "missing_policy"]
V3_METRICS = ["success_probability", "ECS", "total_resource_cost", "total_cx", "oracle_cx", "oracle_depth",
              "grover_iterations", "ideal_success_true_M", "circuit_depth"]
V3_HEADLINE_METHODS = [
    "standard_grover", "standard_grover_exact", "standard_grover_retry",
    "standard_grover-indepM", "standard_grover_exact-indepM", "standard_grover_retry-indepM",
    "CARE-QSearch-adaptive",
    "CARE-Fuse", "CARE-Fuse-95", "CARE-Fuse-oracleM", "CARE-Fuse-95-oracleM",
]
V3_ORDERING_METHODS = ["random_order_grover", "rarity_only_grover", "gate_cost_only_grover", "CARE-QSearch-oracle-M"]
V3_BASELINES = ["standard_grover", "standard_grover_exact"]
# Same-information baseline for the independence-regime planners.
V3_SAME_REGIME_BASELINE = "standard_grover-indepM"


def load_v3_raw(path) -> pd.DataFrame:
    raw = pd.read_csv(path, low_memory=False)
    raw["excluded_zero_match"] = raw["excluded_zero_match"].astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])
    raw["info_regime"] = raw["info_regime"].fillna("").astype(str)
    raw["missing_policy"] = raw["missing_policy"].fillna("").astype(str)
    raw["is_classical"] = raw["method"].astype(str).str.startswith("classical")
    raw["condition"] = np.where(
        raw["missingness"] == 0,
        "noise=" + raw["noise_level"].astype(str),
        "missing=" + raw["missingness"].map(lambda x: f"{x:g}") + "|" + raw["missing_policy"],
    )
    raw["prevalence_stratum"] = np.where(raw["M"] / raw["N"] < 0.25, "M/N<1/4", "M/N>=1/4")
    return raw


def _is_clean(df: pd.DataFrame) -> pd.Series:
    return (df["noise_level"] == "clean") & (df["missingness"] == 0)


class ClusterBootstrap:
    """Percentile intervals from resampling (dataset, query) clusters with replacement.

    One multiplicity matrix (B x G) is drawn from numpy.random.default_rng(seed) and shared
    by every statistic, so all intervals use the same resamples. The statistic of a resample
    is the pooled mean (or median) over all rows of the drawn clusters.
    """

    def __init__(self, clusters, B: int = BOOT_B, seed: int = BOOT_SEED):
        self.clusters = sorted(set(clusters))
        self.index = {c: i for i, c in enumerate(self.clusters)}
        G = len(self.clusters)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, G, size=(B, G))
        self.mult = np.zeros((B, G))
        for g in range(G):
            self.mult[:, g] = (draws == g).sum(axis=1)
        self.B = B
        self.seed = seed

    def ids(self, df: pd.DataFrame) -> np.ndarray:
        keys = list(zip(*(df[c].astype(str) for c in CLUSTER_COLS)))
        return np.array([self.index[k] for k in keys], dtype=int)

    def mean_ci(self, values, ids) -> tuple[float, float]:
        v = np.asarray(values, dtype=float)
        ok = np.isfinite(v)
        if not ok.any():
            return (float("nan"), float("nan"))
        G = len(self.clusters)
        sums = np.bincount(ids[ok], weights=v[ok], minlength=G)
        cnts = np.bincount(ids[ok], minlength=G).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = (self.mult @ sums) / (self.mult @ cnts)
        boot = boot[np.isfinite(boot)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return float(lo), float(hi)

    def median_ci(self, values, ids, chunk: int = 400) -> tuple[float, float]:
        v = np.asarray(values, dtype=float)
        ok = np.isfinite(v)
        if not ok.any():
            return (float("nan"), float("nan"))
        order = np.argsort(v[ok], kind="stable")
        vs = v[ok][order]
        cs = ids[ok][order]
        n = len(vs)
        meds = []
        for start in range(0, self.B, chunk):
            W = self.mult[start:start + chunk][:, cs]
            cw = np.cumsum(W, axis=1)
            tot = cw[:, -1]
            lo_pos = np.floor((tot + 1) / 2.0)
            hi_pos = np.ceil((tot + 1) / 2.0)
            i_lo = np.minimum((cw < lo_pos[:, None]).sum(axis=1), n - 1)
            i_hi = np.minimum((cw < hi_pos[:, None]).sum(axis=1), n - 1)
            med = 0.5 * (vs[i_lo] + vs[i_hi])
            med[tot == 0] = np.nan
            meds.append(med)
        boot = np.concatenate(meds)
        boot = boot[np.isfinite(boot)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return float(lo), float(hi)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def describe_metric(values: pd.Series, boot: ClusterBootstrap | None = None, ids: np.ndarray | None = None,
                    median_ci: bool = False) -> dict:
    """Mean, s.d., median, IQR and the count of non-finite values; cluster CIs when asked."""
    v = _num(values).to_numpy(dtype=float)
    finite = np.isfinite(v)
    out = {"n": int(len(v)), "n_nonfinite": int((~finite & ~np.isnan(v)).sum()), "n_missing": int(np.isnan(v).sum())}
    f = v[finite]
    if len(f):
        out.update({
            "mean": float(f.mean()),
            "sd": float(f.std(ddof=1)) if len(f) > 1 else 0.0,
            "median": float(np.median(f)),
            "q25": float(np.percentile(f, 25)),
            "q75": float(np.percentile(f, 75)),
        })
    else:
        out.update({"mean": float("nan"), "sd": float("nan"), "median": float("nan"), "q25": float("nan"), "q75": float("nan")})
    if boot is not None and ids is not None and len(f):
        out["mean_ci95"] = list(boot.mean_ci(v, ids))
        if median_ci:
            out["median_ci95"] = list(boot.median_ci(v, ids))
    return out


def summarize_methods(df: pd.DataFrame, methods: list[str], metrics: list[str], boot: ClusterBootstrap | None = None,
                      ci_methods: list[str] | None = None, median_ci_metrics: tuple[str, ...] = ()) -> dict:
    out = {}
    for method in methods:
        g = df[df["method"] == method]
        if g.empty:
            continue
        use_ci = boot is not None and (ci_methods is None or method in ci_methods)
        ids = boot.ids(g) if use_ci else None
        out[method] = {
            "info_regime": str(g["info_regime"].iloc[0]),
            "rows": int(len(g)),
            **{m: describe_metric(g[m], boot if use_ci else None, ids, median_ci=m in median_ci_metrics)
               for m in metrics if m in g.columns},
        }
    return out


def paired_differences_v3(df: pd.DataFrame, treatments: list[str], baseline: str, metrics: list[str],
                          boot: ClusterBootstrap | None = None, ci: bool = True) -> dict:
    """Treatment minus baseline on the same (cell, setting); both rows must be included."""
    base = df[df["method"] == baseline].set_index(PAIR_KEYS)
    out = {}
    for t in treatments:
        if t == baseline:
            continue
        tr = df[df["method"] == t].set_index(PAIR_KEYS)
        common = tr.index.intersection(base.index)
        if not len(common):
            continue
        res = {"n_pairs": int(len(common))}
        keys = common.to_frame(index=False)
        ids = boot.ids(keys) if (boot is not None and ci) else None
        for m in metrics:
            a = _num(tr.loc[common, m]).to_numpy(dtype=float)
            b = _num(base.loc[common, m]).to_numpy(dtype=float)
            ok = np.isfinite(a) & np.isfinite(b)
            d = np.where(ok, a - b, np.nan)
            entry = {"n_finite_pairs": int(ok.sum())}
            if ok.any():
                entry.update({
                    "mean_difference": float(np.nanmean(d)),
                    "median_difference": float(np.nanmedian(d)),
                    "share_lower": float((d[ok] < 0).mean()),
                    "share_equal": float((d[ok] == 0).mean()),
                    "share_higher": float((d[ok] > 0).mean()),
                })
                pos = ok & (b > 0) & (a >= 0)
                if m in {"ECS", "total_resource_cost", "total_cx"} and pos.any():
                    entry["median_ratio"] = float(np.median(a[pos] / b[pos]))
                if ids is not None:
                    entry["mean_difference_ci95"] = list(boot.mean_ci(d, ids))
            res[m] = entry
        out[t] = res
    return out


def aggregate_results_v3(raw: pd.DataFrame) -> pd.DataFrame:
    """Per (method, setting, dataset, N, K) means of the main v3 metrics (excluded rows dropped)."""
    q = raw[~raw["is_classical"] & ~raw["excluded_zero_match"]].copy()
    for m in ["success_probability", "ECS", "total_resource_cost", "total_cx", "grover_iterations", "ideal_success_true_M"]:
        q[m] = _num(q[m])
    q["ECS_finite"] = q["ECS"].where(np.isfinite(q["ECS"]))
    group = ["method", "info_regime", "noise_level", "missingness", "missing_policy", "dataset", "N", "K"]
    agg = q.groupby(group, dropna=False).agg(
        rows=("success_probability", "size"),
        success_mean=("success_probability", "mean"),
        success_sd=("success_probability", "std"),
        ideal_success_mean=("ideal_success_true_M", "mean"),
        ECS_mean=("ECS_finite", "mean"),
        ECS_median=("ECS_finite", "median"),
        ECS_nonfinite=("ECS_finite", lambda s: int(s.isna().sum())),
        total_cost_mean=("total_resource_cost", "mean"),
        total_cx_mean=("total_cx", "mean"),
        iterations_mean=("grover_iterations", "mean"),
    ).reset_index()
    return agg


def _counts_table(raw: pd.DataFrame) -> list[dict]:
    g = raw.groupby(["method", "info_regime", "noise_level", "missingness", "missing_policy"], dropna=False)
    rows = []
    for keys, d in g:
        method, regime, noise, miss, pol = keys
        rows.append({"method": method, "info_regime": regime, "noise_level": noise, "missingness": float(miss),
                     "missing_policy": pol, "rows": int(len(d)), "excluded_zero_match": int(d["excluded_zero_match"].sum()),
                     "unique_cells": int(d[["dataset", "query_id", "seed", "N"]].drop_duplicates().shape[0])})
    return rows


def _content_duplicates(raw: pd.DataFrame) -> int:
    cols = [c for c in raw.columns if c not in {"experiment_id", "runtime", "condition", "prevalence_stratum", "is_classical"}]
    return int(raw.duplicated(cols).sum())


def check_against_cell_costs(raw: pd.DataFrame, cell_costs_path) -> dict:
    """Compare the compiled costs and the independence estimate with analysis/results/cell_costs.csv."""
    from pathlib import Path

    path = Path(cell_costs_path)
    if not path.exists():
        return {"available": False, "path": str(path)}
    cc = pd.read_csv(path)
    q = raw[(raw["method"] == "standard_grover") & (raw["missingness"] == 0) & (raw["noise_level"] == "clean")]
    key = ["dataset", "query_id", "seed", "N"]
    m = q.merge(cc, on=key, how="left", suffixes=("", "_cc"), indicator=True)
    found = m["_merge"] == "both"
    res = {"available": True, "path": str(path), "cells_in_benchmark": int(len(q)), "cells_matched": int(found.sum()),
           "cells_in_cell_costs": int(len(cc))}
    m = m[found]
    checks = {
        "M": ("M", "M_cc"),
        "oracle_cx": ("oracle_cx", "A_oracle_cx"), "oracle_depth": ("oracle_depth", "A_oracle_depth"),
        "oracle_oneq": ("oracle_oneq", "A_oracle_oneq"), "diffusion_cx": ("diffusion_cx", "B_diff_cx"),
        "diffusion_depth": ("diffusion_depth", "B_diff_depth"), "diffusion_oneq": ("diffusion_oneq", "B_diff_oneq"),
    }
    for name, (a, b) in checks.items():
        if a in m and b in m:
            res[f"{name}_mismatches"] = int((_num(m[a]) != _num(m[b])).sum())
    if "M_independence_raw" in m and "M_independence" in m:
        res["M_independence_max_abs_diff"] = float((_num(m["M_independence_raw"]) - _num(m["M_independence"])).abs().max())
    return res


def build_v3_numbers(raw: pd.DataFrame, B: int = BOOT_B, seed: int = BOOT_SEED, cell_costs_path=None) -> dict:
    """Everything the manuscript needs from the v3 benchmark, as one JSON-ready dict."""
    q = raw[~raw["is_classical"]]
    inc = q[~q["excluded_zero_match"]].copy()
    for m in V3_METRICS:
        if m in inc.columns:
            inc[m] = _num(inc[m])
    boot = ClusterBootstrap(zip(*(inc[c].astype(str) for c in CLUSTER_COLS)), B=B, seed=seed)
    methods = [m for m in raw["method"].drop_duplicates().tolist() if not str(m).startswith("classical")]
    headline = [m for m in V3_HEADLINE_METHODS if m in methods]
    clean = inc[_is_clean(inc)]
    summary_metrics = ["success_probability", "ideal_success_true_M", "oracle_cx", "oracle_depth", "total_resource_cost",
                       "total_cx", "ECS", "grover_iterations", "circuit_depth"]
    out: dict = {
        "description": (
            "v3 benchmark: compiled model-A oracle costs (attribute access, data loading not counted), "
            "C = n1q + 10 CX, C_total(k) = k (C_oracle + C_diffusion) + 2n, global depolarising noise per iteration "
            "and readout error, success = probability that the measured record is a true match (complete data), "
            "ECS = expected weighted cost to the first verified hit. Means and medians over rows; 95% intervals are "
            f"percentile intervals from {B} cluster-bootstrap resamples of the 16 (dataset, query) clusters, "
            f"numpy default_rng({seed}). Rows whose oracle marks no record (strict policy after missingness) are excluded "
            "and counted. 'clean' = no noise and no missing data; 'all_conditions' pools every included row (4 noise "
            "levels without missing data and 8 missing-data settings without noise)."
        ),
        "bootstrap": {"B": B, "seed": seed, "clusters": len(boot.clusters), "unit": "(dataset, query_id)"},
    }
    # Row counts and uniqueness.
    out["row_counts"] = {
        "total_rows": int(len(raw)),
        "quantum_rows": int(len(q)),
        "classical_rows": int(raw["is_classical"].sum()),
        "excluded_zero_match_rows": int(q["excluded_zero_match"].sum()),
        "included_quantum_rows": int(len(inc)),
        "cells": int(raw[["dataset", "query_id", "seed", "N"]].drop_duplicates().shape[0]),
        "duplicate_experiment_ids": int(raw["experiment_id"].duplicated().sum()),
        "duplicate_content_rows": _content_duplicates(raw),
        "by_method": {m: int(c) for m, c in raw.groupby("method").size().items()},
        "by_method_and_condition": _counts_table(raw),
    }
    ex = q[q["excluded_zero_match"] & (q["method"] == "standard_grover")]
    out["exclusions"] = {
        "rule": "strict policy rows whose oracle marks no record after missingness (M_marked = 0); every method of that cell and setting is excluded",
        "cell_settings_excluded": int(len(ex)),
        "by_missingness": {f"{k:g}": int(v) for k, v in ex.groupby("missingness").size().items()},
        "cell_settings_strict_total": int(((q["method"] == "standard_grover") & (q["missing_policy"] == "strict")).sum()),
    }
    # Tables.
    out["clean"] = summarize_methods(clean, methods, summary_metrics, boot, ci_methods=headline,
                                     median_ci_metrics=("ECS",))
    out["all_conditions"] = summarize_methods(inc, methods, summary_metrics, boot, ci_methods=headline,
                                              median_ci_metrics=("ECS",))
    noise_rows = inc[inc["missingness"] == 0]
    out["by_noise_level"] = {
        str(level): summarize_methods(noise_rows[noise_rows["noise_level"] == level], methods,
                                      ["success_probability", "ECS", "total_resource_cost", "grover_iterations"])
        for level in ["clean", "low", "medium", "high"] if (noise_rows["noise_level"] == level).any()
    }
    miss_rows = inc[inc["missingness"] > 0]
    out["by_missingness"] = {}
    for (miss, pol), g in miss_rows.groupby(["missingness", "missing_policy"]):
        out["by_missingness"][f"{miss:g}|{pol}"] = summarize_methods(
            g, methods, ["success_probability", "ECS", "total_resource_cost", "ideal_success_true_M"])
    paired_metrics = ["success_probability", "ECS", "total_resource_cost", "total_cx"]
    for baseline in V3_BASELINES:
        out[f"paired_vs_{baseline}"] = {
            "clean": paired_differences_v3(clean, methods, baseline, paired_metrics, boot),
            "all_conditions": paired_differences_v3(inc, methods, baseline, paired_metrics, boot),
        }
    indep = [m for m in methods if m.endswith("indepM") or m in {"CARE-Fuse", "CARE-Fuse-95"}]
    out[f"paired_vs_{V3_SAME_REGIME_BASELINE}"] = {
        "note": "independence-regime planners against the standard rule with the same estimate M_hat",
        "clean": paired_differences_v3(clean, indep, V3_SAME_REGIME_BASELINE, paired_metrics, boot),
        "all_conditions": paired_differences_v3(inc, indep, V3_SAME_REGIME_BASELINE, paired_metrics, boot),
    }
    # Ordering ablation: compiled costs do not depend on the predicate order.
    std = inc[inc["method"] == "standard_grover"].set_index(PAIR_KEYS)
    order_check = {}
    for m in V3_ORDERING_METHODS:
        g = inc[inc["method"] == m].set_index(PAIR_KEYS)
        common = g.index.intersection(std.index)
        if len(common):
            order_check[m] = {
                "pairs": int(len(common)),
                "max_abs_total_cost_difference": float((g.loc[common, "total_resource_cost"] - std.loc[common, "total_resource_cost"]).abs().max()),
                "max_abs_success_difference": float((g.loc[common, "success_probability"] - std.loc[common, "success_probability"]).abs().max()),
                "share_with_different_predicate_order": float((g.loc[common, "predicate_order"] != std.loc[common, "predicate_order"]).mean()),
            }
    out["ordering_ablation_check"] = order_check
    # Strata (clean): prevalence M/N and K.
    out["clean_by_prevalence_stratum"] = {
        s: summarize_methods(clean[clean["prevalence_stratum"] == s], headline, ["success_probability", "ECS", "total_resource_cost"])
        for s in ["M/N<1/4", "M/N>=1/4"]
    }
    out["clean_by_K"] = {
        str(int(k)): summarize_methods(clean[clean["K"] == k], headline, ["success_probability", "ECS", "total_resource_cost", "oracle_cx", "oracle_depth"])
        for k in sorted(clean["K"].unique())
    }
    out["clean_by_N"] = {
        str(int(n)): summarize_methods(clean[clean["N"] == n], headline, ["success_probability", "ECS", "total_resource_cost"])
        for n in sorted(clean["N"].unique())
    }
    # Independence estimate quality (rows of the main estimate, no missing data).
    est = clean[clean["method"] == "CARE-Fuse"]
    if not est.empty:
        e = _num(est["estimated_M"])
        t = _num(est["M_marked"])
        out["independence_estimate"] = {
            "cells": int(len(est)),
            "exact_share": float((e == t).mean()),
            "median_abs_error": float((e - t).abs().median()),
            "median_ratio_estimate_to_true": float((e / t).median()),
            "share_underestimate": float((e < t).mean()),
            "share_overestimate": float((e > t).mean()),
        }
    if cell_costs_path is not None:
        out["cell_costs_check"] = check_against_cell_costs(raw, cell_costs_path)
    # Headline: compact numbers with intervals.
    head = {}
    for scope_name, scope in [("clean", out["clean"]), ("all_conditions", out["all_conditions"])]:
        head[scope_name] = {}
        for m in headline:
            if m not in scope:
                continue
            s = scope[m]
            head[scope_name][m] = {
                "info_regime": s["info_regime"],
                "success_mean": s["success_probability"]["mean"],
                "success_mean_ci95": s["success_probability"].get("mean_ci95"),
                "ECS_mean": s["ECS"]["mean"],
                "ECS_mean_ci95": s["ECS"].get("mean_ci95"),
                "ECS_median": s["ECS"]["median"],
                "ECS_median_ci95": s["ECS"].get("median_ci95"),
                "ECS_nonfinite_rows": s["ECS"]["n_nonfinite"],
                "total_cost_mean": s["total_resource_cost"]["mean"],
                "total_cost_mean_ci95": s["total_resource_cost"].get("mean_ci95"),
                "rows": s["rows"],
            }
    out["headline"] = head
    return out


def _json_safe(obj):
    """Strict JSON: numpy scalars to Python numbers, NaN and infinities to None."""
    import math

    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def validate_v3_raw(raw: pd.DataFrame) -> list[str]:
    """Consistency checks of the v3 raw results; returns a list of failures (empty = pass)."""
    failures = []
    if raw["experiment_id"].duplicated().any():
        failures.append(f"{int(raw['experiment_id'].duplicated().sum())} duplicate experiment_id values")
    dup = _content_duplicates(raw)
    if dup:
        failures.append(f"{dup} duplicate rows (all columns except the id)")
    inc = raw[~raw["is_classical"] & ~raw["excluded_zero_match"]]
    p = _num(inc["success_probability"])
    if not p.between(0, 1).all():
        failures.append("success probability outside [0, 1] or missing on an included row")
    if not {"cleveland", "statlog"}.issubset(set(raw["dataset"])):
        failures.append("both datasets are not represented")
    for method in ["standard_grover", "standard_grover_exact", "standard_grover_retry", "CARE-QSearch-adaptive",
                   "CARE-Fuse", "CARE-Fuse-95", "CARE-Fuse-oracleM", "CARE-Fuse-95-oracleM"]:
        if method not in set(raw["method"]):
            failures.append(f"missing method {method}")
    zero_miss = raw[raw["missingness"] == 0]
    if (zero_miss["missing_policy"] != "none").any():
        failures.append("rows without missing data carry a missing-data policy other than 'none'")
    cls = raw[raw["is_classical"]]
    if cls.duplicated(["dataset", "query_id", "seed", "N", "missingness", "method"]).any():
        failures.append("classical baselines repeated within one missingness level")
    return failures


def run_v3_analysis(raw_path, queries: pd.DataFrame, ds_summary: pd.DataFrame, out, cfg, make_figures: bool = True,
                    B: int = BOOT_B) -> dict:
    """Aggregation, tables, figures and output/manuscript_summary/v3_numbers.json for a v3 run."""
    import json
    from pathlib import Path

    from .config import CELL_COSTS_CSV
    from .tables import write_tables_v3

    out = Path(out)
    raw = load_v3_raw(raw_path)
    if raw.empty:
        raise RuntimeError("No raw results available for analysis")
    agg = aggregate_results_v3(raw)
    (out / "aggregated_results").mkdir(parents=True, exist_ok=True)
    agg.to_csv(out / "aggregated_results" / "aggregated_results.csv", index=False)
    numbers = build_v3_numbers(raw, B=B, cell_costs_path=CELL_COSTS_CSV)
    numbers["mode"] = cfg.mode
    numbers["config"] = cfg.to_dict()
    summ = out / "manuscript_summary"
    summ.mkdir(parents=True, exist_ok=True)
    (summ / "v3_numbers.json").write_text(json.dumps(_json_safe(numbers), indent=2), encoding="utf-8")
    write_tables_v3(numbers, ds_summary, queries, out)
    if make_figures:
        from .plotting import generate_figures_v3

        generate_figures_v3(raw, out)
    failures = validate_v3_raw(raw)
    msg = "EXPERIMENT VALIDATION (v3): PASS" if not failures else "EXPERIMENT VALIDATION (v3): FAIL\n" + "\n".join(failures)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / "validation.txt").write_text(msg + "\n", encoding="utf-8")
    print(msg)
    # Plain-text key numbers.
    lines = ["CARE-QSearch v3 benchmark: key numbers (means; 95% cluster-bootstrap intervals over (dataset, query))", ""]
    for scope in ["clean", "all_conditions"]:
        lines.append(f"[{scope}]")
        for m, h in numbers["headline"].get(scope, {}).items():
            ci_s = h.get("success_mean_ci95") or [float("nan")] * 2
            ci_c = h.get("ECS_median_ci95") or [float("nan")] * 2
            lines.append(
                f"{m:30s} regime={h['info_regime']:12s} success={h['success_mean']:.4f} [{ci_s[0]:.4f}, {ci_s[1]:.4f}] "
                f"ECS mean={h['ECS_mean']:.1f} median={h['ECS_median']:.1f} [{ci_c[0]:.1f}, {ci_c[1]:.1f}] "
                f"cost={h['total_cost_mean']:.1f} rows={h['rows']}"
            )
        lines.append("")
    lines.append(f"Excluded cell settings (strict policy, oracle marks no record): {numbers['exclusions']['cell_settings_excluded']}")
    lines.append(f"Validation: {msg.splitlines()[0]}")
    (summ / "key_numbers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "profile": "v3",
        "rows": int(len(raw)),
        "included_quantum_rows": numbers["row_counts"]["included_quantum_rows"],
        "excluded_zero_match_rows": numbers["row_counts"]["excluded_zero_match_rows"],
        "validation": msg.splitlines()[0],
        "headline_clean": {m: {"success": h["success_mean"], "ECS_median": h["ECS_median"], "cost": h["total_cost_mean"]}
                           for m, h in numbers["headline"].get("clean", {}).items()},
        "output_directory": str(out),
    }
