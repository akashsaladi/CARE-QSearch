#!/usr/bin/env python3
"""What planning without the marked count M costs, and which plan is best without it.

The first submission planned CARE-Fuse with the true M.  This study replaces it by
estimates a planner can obtain and by plans that need no estimate, on all 480
benchmark cells (src/cells.py) with the compiled model-B costs of
analysis/results/cell_costs.csv.

Estimators of M (src/unknown_m.py)
  ind    attribute independence  N prod_j s_j (per-predicate prevalence on the searched records)
  rel    relation statistics     N M_full / N_full (joint selectivity on the whole table)
  samp   classical sampling of ceil(sqrt N) records, Beta(1/2, 1/2) posterior (cost: the checks)
  sampx  the same sample taken sequentially, stopping at the first match (a match ends the search)
  cnt    quantum counting (Brassard, Hoyer, Tapp) with t = ceil(n/2) + 1 precision qubits; cost
         2^t - 1 controlled iterations (structured control, see below) + inverse QFT
  cntG   the same with the overhead of Qiskit's generic QuantumCircuit.control()
Planners (applied to each estimate): std (floor(pi/4 sqrt(N/M_hat))), f95 (Fuse-95),
  minecs (minimum ECS at M_hat), robust (max-min success over an interval for M),
  fpE / fp95 (fixed-point search of Yoder, Low and Chuang with w = lower end of the
  interval; fpE minimises the guaranteed ECS, fp95 guarantees success >= 0.95).
  Intervals: posterior 90% credible intervals (samp, cnt) or [M_hat/kappa, M_hat kappa] with
  kappa calibrated leave-one-query-out (ind, rel).
No estimate: bbht (benchmark schedule, early stopping, restart), bbht0 (original BBHT),
  fpE:none and fp95:none (fixed point with w = 1/N).
References with the true M: std, f95, minecs (= minimum ECS in unit c), fpE.

Metrics per cell, exact (random estimates are averaged over their exact laws):
  success, retention (P >= 0.95 P_{k_std}(true M), same noise regime), expected cost to
  the first verified hit (ECS) in units q (oracle calls + record checks), c (compiled
  weighted cost with every record check priced as one compiled oracle call) and c0 (the
  specification's C_total, record checks unpriced); ratios to the minimum ECS with the
  true M (ratio_c0 uses the c-optimal plan).
Regimes: clean, low (p2 = 1e-5, readout 0.005), medium (p2 = 1e-4, readout 0.01).
Statistics: (dataset, query) cluster bootstrap, B = 10000, default_rng(20261208); strata
by K and by M/N < 1/4.

Usage (repository root):
  python analysis/unknown_m_study.py [--quick] [--out-dir DIR] [--boot B] [--reuse-circuits]
Outputs (all in --out-dir, default analysis/results):
  unknownM_summary.json        every number quoted from this study
  unknownM_cells.csv           per cell, regime and policy
  unknownM_counting_t.csv      counting with other numbers of precision qubits
  unknownM_estimators.csv      per-cell estimates, errors and intervals
  unknownM_circuits.csv        compiled controlled-iteration and fixed-point iterate costs
  unknownM_fig_ecs_ratio.png / .pdf
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import unknown_m as U  # noqa: E402

CELL_COSTS = ROOT / "analysis" / "results" / "cell_costs.csv"
RAW_RESULTS = ROOT / "output" / "raw_results" / "raw_results.csv"
SEED = 20261208
PREFIX = "unknownM_"
PLANNERS = ("std", "f95", "minecs", "robust", "fpE", "fp95")
ESTIMATORS = ("ind", "rel", "samp", "sampx", "cnt", "cntG")
NONE_POLICIES = ("bbht:none", "bbht0:none", "fpE:none", "fp95:none")
ORACLE_POLICIES = ("std:oracle", "f95:oracle", "minecs:oracle", "fpE:oracle")
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def wcost(d: dict) -> float:
    return float(d["oneq"] + U.ALPHA * d["cx"])


def t_default(n: int) -> int:
    return int(math.ceil(n / 2)) + 1


def t_range(n: int) -> list[int]:
    return list(range(1, t_default(n) + 2))


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------

def truths_of(cell: dict) -> list[set]:
    from src.query_generator import evaluate_condition
    sub = cell["sub"]
    return [set(map(int, sub.index[evaluate_condition(sub, c).to_numpy(dtype=bool)])) for c in cell["conditions"]]


def compile_cell_costs(keys: set | None) -> pd.DataFrame:
    """Fallback when analysis/results/cell_costs.csv is absent: the model-B columns this study uses."""
    from src import circuits as C
    from src.cells import iter_cells
    rows = []
    for cell in iter_cells():
        key = (cell["dataset"], cell["query_id"], cell["seed"], cell["N"])
        if keys is not None and key not in keys:
            continue
        N, K = cell["N"], cell["K"]
        n = int(round(math.log2(N)))
        tr = truths_of(cell)
        s = [len(x) / N for x in tr]
        row = {k: cell[k] for k in ("dataset", "query_id", "K", "seed", "N", "M", "M_full", "N_full")}
        row.update(n=n, prevalences="|".join(f"{v:.6f}" for v in s), M_independence=N * math.prod(s),
                   labels=" | ".join(c.label() for c in cell["conditions"]))
        for pre, c in (("B_oracle", C.count_ops(C.bitmap_oracle(N, tr))), ("B_diff", C.diffusion_counts(n, idle=K)),
                       ("B_mark", C.mark_flags_counts(K, idle=n))):
            for k2 in ("cx", "depth", "oneq"):
                row[f"{pre}_{k2}"] = c[k2]
        rows.append(row)
    return pd.DataFrame(rows)


def load_cells(quick: bool) -> tuple[pd.DataFrame, str]:
    if CELL_COSTS.exists():
        df = pd.read_csv(CELL_COSTS)
        source = str(CELL_COSTS.relative_to(ROOT))
        if quick:
            df = df[df["seed"] == 11]
    else:
        if not quick:
            raise SystemExit("analysis/results/cell_costs.csv is missing; run analysis/cell_costs.py or use --quick")
        df = compile_cell_costs(None)
        df = df[df["seed"] == 11]
        source = "compiled by this script (cell_costs.csv absent; seed 11 only)"
    df = df.sort_values(["dataset", "query_id", "seed", "N"]).reset_index(drop=True)
    df["n"] = np.round(np.log2(df["N"])).astype(int)
    df["f"] = df["M"] / df["N"]
    df["cluster"] = df["dataset"] + ":" + df["query_id"]
    df["group"] = df["query_id"].str.split("_").str[-1]          # same query number on both datasets
    for part in ("oracle", "diff", "mark"):
        df[f"C_{part}"] = df[f"B_{part}_oneq"] + U.ALPHA * df[f"B_{part}_cx"]
    df["C_it"] = df["C_oracle"] + df["C_diff"]
    df["cx_it"] = df["B_oracle_cx"] + df["B_diff_cx"]
    df["oneq_it"] = df["B_oracle_oneq"] + df["B_diff_oneq"]
    df["M_ind_raw"] = df["M_independence"].astype(float)
    df["M_rel_raw"] = df["N"] * df["M_full"] / df["N_full"]
    df["E_M_construction"] = [U.expected_m_under_construction(int(a), int(b), int(c))
                              for a, b, c in zip(df["N"], df["M_full"], df["N_full"])]
    df["M_ind"] = [U.clip_round(x, int(N)) for x, N in zip(df["M_ind_raw"], df["N"])]
    df["M_rel"] = [U.clip_round(x, int(N)) for x, N in zip(df["M_rel_raw"], df["N"])]
    return df, source


# ---------------------------------------------------------------------------
# Circuits: controlled iterations, fixed-point iterates, inverse QFT
# ---------------------------------------------------------------------------

def pick_circuit_cells(Ns: set, Ks: set) -> dict:
    """First Cleveland query of each K at seed 11, for each N (same choice in every run)."""
    from src.cells import iter_cells
    pick = {}
    for cell in iter_cells():
        if cell["dataset"] != "cleveland" or cell["seed"] != 11:
            continue
        key = (cell["N"], cell["K"])
        if cell["N"] in Ns and cell["K"] in Ks and key not in pick:
            pick[key] = cell
    return pick


def measure_circuits(quick: bool, cells: pd.DataFrame) -> dict:
    from qiskit.quantum_info import Operator
    from src import circuits as C

    if quick:
        s_N, s_K = [8, 16], [1, 3, 5]
        g_pairs = [(8, 1), (8, 3), (8, 5)]
        ns_parts = [3, 4, 5, 6, 7, 8]
    else:
        s_N, s_K = [8, 16, 32, 64], [1, 2, 3, 4, 5]
        g_pairs = [(N, K) for N in (8, 16, 32) for K in (1, 3, 5)] + [(64, 1)]
        ns_parts = [3, 4, 5, 6, 7, 8]
    pick = pick_circuit_cells(set(s_N) | {p[0] for p in g_pairs}, set(s_K) | {p[1] for p in g_pairs})
    rows = []
    for (N, K) in sorted(set((N, K) for N in s_N for K in s_K) | set(g_pairs)):
        cell = pick[(N, K)]
        tr = truths_of(cell)
        n = int(round(math.log2(N)))
        G = U.grover_iteration_circuit(N, tr)
        rec = {"N": N, "K": K, "n": n, "query_id": cell["query_id"], "dataset": cell["dataset"], "seed": 11}
        t1 = time.time()
        g = C.count_ops(G)
        gi = C.count_ops(U.grover_iteration_circuit(N, tr, extra_idle=1))
        s = C.count_ops(U.controlled_iteration_structured(N, tr))
        rec.update({f"G_{k}": g[k] for k in ("cx", "oneq", "depth")})
        rec.update({f"Gidle_{k}": gi[k] for k in ("cx", "oneq", "depth")})
        rec.update({f"Cstruct_{k}": s[k] for k in ("cx", "oneq", "depth")})
        rec["t_struct_s"] = time.time() - t1
        if (N, K) in g_pairs:
            t1 = time.time()
            cg = C.count_ops(G.control(1))
            rec.update({f"Cgeneric_{k}": cg[k] for k in ("cx", "oneq", "depth")})
            rec["t_generic_s"] = time.time() - t1
        if N <= 16 and n + K + 1 <= 9:
            # the structured circuit and Qiskit's control() are the same unitary
            a = Operator(G.control(1)).data
            b = Operator(U.controlled_iteration_structured(N, tr)).data
            rec["struct_vs_generic_maxdiff"] = float(np.max(np.abs(a - b)))
        # generalised fixed-point iterate compiled whole, for the additivity check
        if N <= (16 if quick else 32):
            y = C.count_ops(U.ylc_iterate_circuit(N, tr, 0.7, -1.3))
            rec.update({f"Ylc_{k}": y[k] for k in ("cx", "oneq", "depth")})
        rows.append(rec)
        log(f"circuits N={N} K={K}: G {wcost(g):.0f}, G+idle {wcost(gi):.0f}, structured {wcost(s):.0f}"
            + (f", generic {wcost({'cx': rec['Cgeneric_cx'], 'oneq': rec['Cgeneric_oneq']}):.0f}"
               f" ({rec['t_generic_s']:.0f}s)" if "Cgeneric_cx" in rec else ""))
    ctrl = pd.DataFrame(rows)

    # components of the generalised iterate: multi-controlled phase on the K flags (n idle) and the
    # generalised diffusion on n qubits (K idle), at two generic angles
    parts = []
    for n in ns_parts:
        for K in range(1, 6):
            rec = {"n": n, "K": K}
            for tag, ang in (("a", 0.7), ("b", 2.1)):
                mcp = C.count_ops(U.mcphase_flags_circuit(K, idle=n, angle=ang))
                yd = C.count_ops(U.ylc_diffusion_circuit(n, ang, idle=K))
                rec.update({f"mcp_{tag}_{k}": mcp[k] for k in ("cx", "oneq")})
                rec.update({f"ydiff_{tag}_{k}": yd[k] for k in ("cx", "oneq")})
            parts.append(rec)
    parts = pd.DataFrame(parts)
    iqft = {}
    for t in range(1, 9):
        c = C.count_ops(U.iqft_circuit(t))
        iqft[t] = {"cx": c["cx"], "oneq": c["oneq"], "w": wcost(c)}
    log("circuits: component and inverse-QFT costs compiled")
    return {"ctrl": ctrl, "parts": parts, "iqft": iqft}


def circuit_tables(circ: dict, cells: pd.DataFrame) -> dict:
    """Derived per-cell costs: generalised iterate, controlled iterate (structured / generic)."""
    ctrl, parts = circ["ctrl"], circ["parts"]
    ctrl = ctrl.copy()
    ctrl["G_w"] = ctrl["G_oneq"] + U.ALPHA * ctrl["G_cx"]
    ctrl["Gidle_w"] = ctrl["Gidle_oneq"] + U.ALPHA * ctrl["Gidle_cx"]
    ctrl["Cstruct_w"] = ctrl["Cstruct_oneq"] + U.ALPHA * ctrl["Cstruct_cx"]
    ctrl["r_struct_w"] = ctrl["Cstruct_w"] / ctrl["Gidle_w"]          # same register width
    ctrl["r_struct_cx"] = ctrl["Cstruct_cx"] / ctrl["Gidle_cx"]
    ctrl["r_struct_1q"] = ctrl["Cstruct_oneq"] / ctrl["Gidle_oneq"]
    ctrl["r_struct_nominal_w"] = ctrl["Cstruct_w"] / ctrl["G_w"]      # against the n + K register
    if "Cgeneric_cx" in ctrl:
        ctrl["Cgeneric_w"] = ctrl["Cgeneric_oneq"] + U.ALPHA * ctrl["Cgeneric_cx"]
        ctrl["r_generic_w"] = ctrl["Cgeneric_w"] / ctrl["G_w"]
        ctrl["r_generic_cx"] = ctrl["Cgeneric_cx"] / ctrl["G_cx"]
        ctrl["r_generic_1q"] = ctrl["Cgeneric_oneq"] / ctrl["G_oneq"]
    # structured ratio applied to every cell: mean over the compiled cells with the same K
    st = ctrl.groupby("K")[["r_struct_w", "r_struct_cx", "r_struct_1q"]].mean()
    allk = ctrl[["r_struct_w", "r_struct_cx", "r_struct_1q"]].mean()
    struct_by_K = {int(K): (st.loc[K] if K in st.index else allk).to_dict() for K in range(1, 6)}
    # generic ratio: measured (N, K); K without a measurement interpolated geometrically between
    # neighbours at the same N; N above the largest compiled N uses that N's value
    gen = ctrl.dropna(subset=["r_generic_w"]) if "r_generic_w" in ctrl else ctrl.iloc[0:0]
    gtab = {(int(r.N), int(r.K)): (r.r_generic_w, r.r_generic_cx, r.r_generic_1q) for r in gen.itertuples()}

    def generic_ratio(N: int, K: int):
        Ns = sorted({a for a, b in gtab if b == K})
        if Ns:
            Nm = max([x for x in Ns if x <= N] or [min(Ns)])
            return gtab[(Nm, K)]
        lo = [b for a, b in gtab if b < K]
        hi = [b for a, b in gtab if b > K]
        if lo and hi:
            a, b = generic_ratio(N, max(lo)), generic_ratio(N, min(hi))
            return tuple(math.sqrt(x * y) for x, y in zip(a, b))
        return generic_ratio(N, (max(lo) if lo else min(hi)))

    pt = parts.set_index(["n", "K"])
    out = {}
    for r in cells.itertuples():
        p = pt.loc[(int(r.n), int(r.K))]
        cx_y = r.B_oracle_cx - r.B_mark_cx + p["mcp_a_cx"] + p["ydiff_a_cx"]
        oq_y = r.B_oracle_oneq - r.B_mark_oneq + p["mcp_a_oneq"] + p["ydiff_a_oneq"]
        sr = struct_by_K[int(r.K)]
        gr = generic_ratio(int(r.N), int(r.K)) if gtab else (math.nan, math.nan, math.nan)
        out[r.Index] = {
            "C_ylc": oq_y + U.ALPHA * cx_y, "cx_ylc": cx_y, "oneq_ylc": oq_y,
            "C_cg": sr["r_struct_w"] * r.C_it, "cx_cg": sr["r_struct_cx"] * r.cx_it, "oneq_cg": sr["r_struct_1q"] * r.oneq_it,
            "C_cgG": gr[0] * r.C_it, "cx_cgG": gr[1] * r.cx_it, "oneq_cgG": gr[2] * r.oneq_it,
        }
    # additivity check of the generalised iterate on the compiled cells
    add = []
    key = cells.set_index(["dataset", "query_id", "seed", "N"])
    for r in ctrl.dropna(subset=["Ylc_cx"]).itertuples() if "Ylc_cx" in ctrl else []:
        k = ("cleveland", r.query_id, 11, int(r.N))
        if k not in key.index:
            continue
        c = key.loc[k]
        p = pt.loc[(int(r.n), int(r.K))]
        pred = (c.B_oracle_oneq - c.B_mark_oneq + p["mcp_a_oneq"] + p["ydiff_a_oneq"]
                + U.ALPHA * (c.B_oracle_cx - c.B_mark_cx + p["mcp_a_cx"] + p["ydiff_a_cx"]))
        whole = r.Ylc_oneq + U.ALPHA * r.Ylc_cx
        add.append({"N": int(r.N), "K": int(r.K), "predicted_w": float(pred), "compiled_w": float(whole),
                    "rel_diff": float(pred / whole - 1.0), "C_it_w": float(c.C_it),
                    "G_compiled_w": float(r.G_w), "G_sum_of_parts_w": float(c.C_it)})
    angle_dep = float(np.max(np.abs(parts[["mcp_a_cx", "mcp_a_oneq", "ydiff_a_cx", "ydiff_a_oneq"]].to_numpy()
                                    - parts[["mcp_b_cx", "mcp_b_oneq", "ydiff_b_cx", "ydiff_b_oneq"]].to_numpy())))
    return {"per_cell": out, "ctrl": ctrl, "struct_by_K": struct_by_K, "generic": gtab,
            "additivity": add, "angle_dependence_max_gates": angle_dep}


# ---------------------------------------------------------------------------
# Verification of the counting law and of the fixed-point sequence
# ---------------------------------------------------------------------------

def verify(quick: bool) -> dict:
    from qiskit.quantum_info import Statevector
    out = {}
    # fixed point: closed form versus exact phase sequence, and the guarantee on [w, 1]
    Lmax = 61 if quick else 159
    deltas = (0.05, 0.2, U.FP95_DELTA, 0.5, 0.7, 0.9, 0.99)
    gap = 0.0
    margin = math.inf
    for L in range(1, Lmax + 1, 2):
        for d in deltas:
            f = np.linspace(0.0, 1.0, 2001)
            gap = max(gap, float(np.max(np.abs(U.ylc_simulate(L, d, f) - U.ylc_success(L, d, f)))))
            fw = np.linspace(U.ylc_w(L, d), 1.0, 2001)
            margin = min(margin, float(np.min(U.ylc_simulate(L, d, fw) - (1.0 - d * d))))
    out["fixed_point_grid"] = {"L_max": Lmax, "deltas": list(deltas), "points_per_curve": 2001,
                               "max_abs_closed_form_minus_simulation": gap,
                               "min_success_minus_guarantee_on_[w,1]": margin}
    rng = np.random.default_rng(SEED)
    gfull = 0.0
    for N in (8, 16, 64, 256):
        for M in (1, 2, 5, N // 3):
            marked = rng.choice(N, M, replace=False)
            for L in (3, 7, 15, 31):
                for d in (0.3, 0.8):
                    gfull = max(gfull, abs(U.ylc_simulate_full(N, marked, L, d) - float(U.ylc_success(L, d, M / N)[0])))
    out["fixed_point_full_space_max_abs_diff"] = gfull
    # Qiskit statevector of the compiled model-B fixed-point circuit on small cells
    pick = pick_circuit_cells({8, 16}, {1, 2, 3})
    qrows = []
    for (N, K), cell in sorted(pick.items()):
        tr = truths_of(cell)
        n = int(round(math.log2(N)))
        marked = sorted(cell["marked"])
        for (L, d) in ((5, 0.5), (9, 0.3), (15, 0.6)):
            sv = Statevector(U.ylc_search_circuit(N, tr, L, d))
            pr = sv.probabilities(list(range(n)))
            pflags0 = float(np.sum(sv.probabilities(list(range(n, n + K)))[0]))
            qrows.append({"N": N, "K": K, "M": len(marked), "L": L, "delta": d,
                          "qiskit": float(pr[marked].sum()),
                          "closed_form": float(U.ylc_success(L, d, len(marked) / N)[0]),
                          "flags_returned_to_zero": pflags0})
    q = pd.DataFrame(qrows)
    out["fixed_point_qiskit"] = {"cases": len(q), "max_abs_diff": float((q.qiskit - q.closed_form).abs().max()),
                                 "min_prob_flags_zero": float(q.flags_returned_to_zero.min())}
    # counting law: Qiskit statevector of the counting circuit (structured controlled iterate)
    crows = []
    for (N, K), t in (((8, 1), 3), ((8, 2), 4), ((16, 1), 3), ((8, 3), 3)):
        if (N, K) not in pick:
            continue
        cell = pick[(N, K)]
        tr = truths_of(cell)
        sv = Statevector(U.counting_circuit(N, tr, t))
        pr = sv.probabilities(list(range(t)))
        ex = U.counting_pmf(len(cell["marked"]) / N, t)[0]
        crows.append({"N": N, "K": K, "M": len(cell["marked"]), "t": t, "max_abs_diff": float(np.max(np.abs(pr - ex)))})
    out["counting_qiskit"] = {"cases": crows, "max_abs_diff": float(max(r["max_abs_diff"] for r in crows))}
    log("verification done: fixed point gap %.1e (margin %.1e), qiskit %.1e; counting %.1e"
        % (gap, margin, out["fixed_point_qiskit"]["max_abs_diff"], out["counting_qiskit"]["max_abs_diff"]))
    return out


# ---------------------------------------------------------------------------
# Leave-one-query-out calibration of the factor interval
# ---------------------------------------------------------------------------

def loqo_kappa(cells: pd.DataFrame, col: str, level: float = U.LEVEL) -> tuple[dict, dict]:
    err = np.abs(np.log(cells["M"] / cells[col])).to_numpy()
    kap = {}
    for g in sorted(cells["group"].unique()):
        kap[g] = float(math.exp(np.quantile(err[(cells["group"] != g).to_numpy()], level)))
    lo_hi = [U.factor_interval(int(m), kap[g], int(N)) for m, g, N in zip(cells[col], cells["group"], cells["N"])]
    cover = np.array([lo <= M <= hi for (lo, hi), M in zip(lo_hi, cells["M"])])
    full = float(math.exp(np.quantile(err, level)))
    return kap, {"kappa_all_queries": full, "heldout_coverage": float(cover.mean()),
                 "mean_interval_width_factor": float(np.mean([hi / lo for lo, hi in lo_hi]))}


# ---------------------------------------------------------------------------
# Per-cell evaluation
# ---------------------------------------------------------------------------

def plan_rows(model: U.CellModel, m_hat: int, lo: int, hi: int, cache: dict) -> dict:
    key = (int(m_hat), int(lo), int(hi))
    if key not in cache:
        out = {}
        for p in ("std", "f95", "minecs"):
            k = model.plan_point(p, m_hat)
            out[p] = (model.eval_k(k), k)
        k = model.plan_robust(lo, hi)
        out["robust"] = (model.eval_k(k), k)
        L, d = model.plan_fp_ecs(lo)
        out["fpE"] = (model.eval_ylc(L, d), L)
        L, d = model.plan_fp95(lo)
        out["fp95"] = (model.eval_ylc(L, d), L)
        cache[key] = out
    return cache[key]


def est_stats(m_hats, los, his, weights, M: int) -> dict:
    m_hats, los, his, w = (np.asarray(x, dtype=float) for x in (m_hats, los, his, weights))
    w = w / w.sum()
    le = np.log(m_hats / M)
    return {"mean_log_err": float(np.sum(w * le)), "mean_abs_log_err": float(np.sum(w * np.abs(le))),
            "p_within_2x": float(np.sum(w * (np.abs(le) <= math.log(2) + 1e-12))),
            "coverage": float(np.sum(w * ((los <= M) & (M <= his)))),
            "mean_m_hat": float(np.sum(w * m_hats)), "mean_width_factor": float(np.sum(w * his / los))}


def counting_block(model: U.CellModel, regime: U.NoiseRegime, t: int, lam_cg: float, C_cg: float,
                   iqft_w: float, cache: dict):
    N, M, n = model.N, model.M, model.n
    T = 2 ** t
    Lam = lam_cg ** (T - 1)
    c_ro_t = regime.readout(t)
    pmf = U.counting_noisy_pmf(M / N, t, Lam, c_ro_t)[0]
    lik = U.counting_noisy_pmf(np.arange(1, N) / N, t, Lam, c_ro_t)
    lo_y, hi_y = U.posterior_intervals(N, lik)
    mh_y = U.counting_point(np.arange(T), t, N)
    per_y = [plan_rows(model, mh_y[y], lo_y[y], hi_y[y], cache) for y in range(T)]
    est = (T - 1) * C_cg + iqft_w + n + 2 * t
    pol = {p: U.mix([py[p][0] for py in per_y], pmf, extra_q=T - 1, extra_c=est, extra_c0=est,
                    extra_calls=T - 1) for p in PLANNERS}
    return pol, est_stats(mh_y, lo_y, hi_y, pmf, M), {"est_cost_c": est, "Lambda": Lam}


def evaluate_cell(r, regime: U.NoiseRegime, kap: dict, ct: dict, iqft: dict) -> tuple[list, list, dict, list]:
    N, M, K, n = int(r.N), int(r.M), int(r.K), int(r.n)
    costs = U.CellCosts(N=N, M=M, K=K, C_oracle=float(r.C_oracle), C_it=float(r.C_it), cx_it=float(r.cx_it),
                        oneq_it=float(r.oneq_it), C_ylc=ct["C_ylc"], cx_ylc=ct["cx_ylc"], oneq_ylc=ct["oneq_ylc"],
                        C_cg=ct["C_cg"], cx_cg=ct["cx_cg"], oneq_cg=ct["oneq_cg"], iqft={})
    model = U.CellModel(costs, regime)
    ref = model.oracle_optimum()
    cache: dict = {}
    recs: dict = {}
    plan_used: dict = {}
    recs["std:oracle"] = model.eval_k(model.k_std_true); plan_used["std:oracle"] = model.k_std_true
    k = model.plan_point("f95", M); recs["f95:oracle"] = model.eval_k(k); plan_used["f95:oracle"] = k
    k = model.plan_point("minecs", M); recs["minecs:oracle"] = model.eval_k(k); plan_used["minecs:oracle"] = k
    L, d = model.plan_fp_ecs(M); recs["fpE:oracle"] = model.eval_ylc(L, d); plan_used["fpE:oracle"] = L
    fp_used = {(L, d, M)}
    est_rows = {}
    for e, mh in (("ind", int(r.M_ind)), ("rel", int(r.M_rel))):
        lo, hi = U.factor_interval(mh, kap[e][r.group], N)
        for p, (res, kk) in plan_rows(model, mh, lo, hi, cache).items():
            recs[f"{p}:{e}"] = res
            plan_used[f"{p}:{e}"] = kk
        est_rows[e] = est_stats([mh], [lo], [hi], [1.0], M)
        fp_used.add((*model.plan_fp_ecs(lo), lo))
        fp_used.add((*model.plan_fp95(lo), lo))
    # classical sampling of m = ceil(sqrt N) records
    m = U.sample_size(N)
    xs, pmf = U.sampling_pmf(N, M, m)
    pts = [U.sampling_point(int(x), m, N) for x in xs]
    ivs = [U.sampling_interval(int(x), m, N) for x in xs]
    per_x = [plan_rows(model, pts[i], *ivs[i], cache) for i in range(len(xs))]
    for i in range(len(xs)):
        if pmf[i] > 0:
            fp_used.add((*model.plan_fp_ecs(ivs[i][0]), ivs[i][0]))
            fp_used.add((*model.plan_fp95(ivs[i][0]), ivs[i][0]))
    for p in PLANNERS:
        recs[f"{p}:samp"] = U.mix([px[p][0] for px in per_x], pmf, extra_q=m, extra_c=m * float(r.C_oracle),
                                  extra_c0=0.0, extra_checks=m)
    est_rows["samp"] = est_stats(pts, [a for a, b in ivs], [b for a, b in ivs], pmf, M)
    # sequential sampling that stops at the first match (the search ends there)
    e_chk, p_none = U.sampling_no_hit_checks(N, M, m)
    for p in PLANNERS:
        r0 = per_x[0][p][0]

        def add(a, b):
            return a + (p_none * b if p_none > 0 else 0.0)
        recs[f"{p}:sampx"] = {"success": math.nan, "retained": math.nan,
                              "ecs_q": add(e_chk, r0["ecs_q"]), "ecs_c": add(e_chk * float(r.C_oracle), r0["ecs_c"]),
                              "ecs_c0": add(0.0, r0["ecs_c0"]), "checks": add(e_chk, r0["checks"]),
                              "calls": add(0.0, r0["calls"])}
    # quantum counting
    tdef = t_default(n)
    trows = []
    cnt_info = {}
    for t in t_range(n):
        pol, est, info = counting_block(model, regime, t, model.lam_cg, ct["C_cg"], iqft[t]["w"], cache)
        if t == tdef:
            for p in PLANNERS:
                recs[f"{p}:cnt"] = pol[p]
            est_rows["cnt"] = est
            cnt_info = info
        for p in PLANNERS:
            trows.append({"t": t, "planner": p, **{k2: pol[p][k2] for k2 in ("success", "retained", "ecs_q", "ecs_c")},
                          "est_mean_abs_log_err": est["mean_abs_log_err"], "est_coverage": est["coverage"]})
    if math.isfinite(ct["C_cgG"]):
        lam_g = regime.lam(ct["cx_cgG"], ct["oneq_cgG"])
        pol, est, info = counting_block(model, regime, tdef, lam_g, ct["C_cgG"], iqft[tdef]["w"], cache)
        for p in PLANNERS:
            recs[f"{p}:cntG"] = pol[p]
        est_rows["cntG"] = est
    # no estimate
    recs["bbht:none"] = model.eval_bbht()
    recs["bbht0:none"] = model.eval_bbht_original()
    L, d = model.plan_fp_ecs(1); recs["fpE:none"] = model.eval_ylc(L, d); plan_used["fpE:none"] = L
    fp_used.add((L, d, 1))
    L, d = model.plan_fp95(1); recs["fp95:none"] = model.eval_ylc(L, d); plan_used["fp95:none"] = L
    fp_used.add((L, d, 1))
    base = {"dataset": r.dataset, "query_id": r.query_id, "K": K, "seed": int(r.seed), "N": N, "M": M,
            "f": M / N, "regime": regime.name}
    rows = []
    for name, res in recs.items():
        planner, info = name.split(":")
        rows.append({**base, "policy": name, "planner": planner, "info": info,
                     "plan": plan_used.get(name, math.nan), **{k2: res[k2] for k2 in U.METRIC_KEYS},
                     "ratio_q": res["ecs_q"] / ref["ecs_q"], "ratio_c": res["ecs_c"] / ref["ecs_c"],
                     "ratio_c0": res["ecs_c0"] / ref["ecs_c0"]})
    for tr in trows:
        tr.update({**base, "ratio_q": tr["ecs_q"] / ref["ecs_q"], "ratio_c": tr["ecs_c"] / ref["ecs_c"]})
    extra = {**base, "ref_k_q": ref["k_q"], "ref_k_c": ref["k_c"], "ref_ecs_q": ref["ecs_q"], "ref_ecs_c": ref["ecs_c"],
             "ref_ecs_c0": ref["ecs_c0"], "k_c0_unconstrained": ref["k_c0_unconstrained"],
             "p_baseline": model.p_baseline, "k_std": model.k_std_true, "lambda_it": model.lam,
             "lambda_cg": model.lam_cg, "cnt_t": tdef, "cnt_est_cost_c": cnt_info.get("est_cost_c", math.nan),
             "cnt_Lambda": cnt_info.get("Lambda", math.nan), "sample_m": m, "sampx_expected_checks": e_chk,
             "sampx_p_no_hit": p_none, "C_it": float(r.C_it), "C_oracle": float(r.C_oracle), "C_ylc": ct["C_ylc"],
             "C_cg": ct["C_cg"], "C_cgG": ct["C_cgG"]}
    for e, st in est_rows.items():
        for k2, v in st.items():
            extra[f"{e}_{k2}"] = v
    return rows, trows, extra, sorted((int(N), int(a), float(b), int(c)) for a, b, c in fp_used)


def check_fixed_point_plans(used: set) -> dict:
    """Every fixed-point plan used: success >= 1 - delta^2 at every marked count M' >= lower bound."""
    worst = math.inf
    n_plans = 0
    for (N, L, d, lo) in used:
        f = np.arange(lo, N) / N
        worst = min(worst, float(np.min(U.ylc_simulate(L, d, f) - (1.0 - d * d))))
        n_plans += 1
    return {"plans_checked": n_plans, "min_success_minus_guarantee": worst}


# ---------------------------------------------------------------------------
# Cluster bootstrap
# ---------------------------------------------------------------------------

def _cluster_counts(rng: np.random.Generator, C: int, B: int) -> np.ndarray:
    draws = rng.integers(0, C, size=(B, C))
    flat = (draws + np.arange(B)[:, None] * C).ravel()
    return np.bincount(flat, minlength=B * C).reshape(B, C)


def _fin(x: float):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return float(x)


class ClusterBoot:
    """Percentile CIs from resampling clusters with replacement (fresh default_rng(SEED) per subset)."""

    def __init__(self, clusters, B: int):
        uniq, codes = np.unique(np.asarray(clusters), return_inverse=True)
        self.n_clusters = len(uniq)
        self.n = len(codes)
        self.W = _cluster_counts(np.random.default_rng(SEED), self.n_clusters, B)[:, codes].astype(np.int32)

    @staticmethod
    def _ci(reps: np.ndarray) -> tuple:
        r = np.where(np.isposinf(reps), 1e300, np.where(np.isneginf(reps), -1e300, reps))
        if np.all(np.isnan(r)):
            return None, None
        lo, hi = np.nanpercentile(r, [2.5, 97.5])
        conv = (lambda v: math.inf if v >= 1e299 else (-math.inf if v <= -1e299 else float(v)))
        return conv(lo), conv(hi)

    def mean(self, v) -> dict:
        v = np.asarray(v, dtype=float)
        ok = ~np.isnan(v)
        if not ok.any():
            return {"est": None, "lo": None, "hi": None}
        W = self.W[:, ok].astype(np.float64)
        x = v[ok]
        inf = np.isinf(x)
        tot = W.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = (W[:, ~inf] @ x[~inf]) / tot
        if inf.any():
            reps = np.where(W[:, inf].sum(axis=1) > 0, math.inf, reps)
        point = math.inf if inf.any() else float(x.mean())
        lo, hi = self._ci(reps)
        return {"est": _fin(point), "lo": _fin(lo), "hi": _fin(hi)}

    def median(self, v) -> dict:
        v = np.asarray(v, dtype=float)
        ok = ~np.isnan(v)
        if not ok.any():
            return {"est": None, "lo": None, "hi": None}
        idx = np.flatnonzero(ok)
        o = np.argsort(v[idx], kind="mergesort")
        sv = v[idx][o]
        W = self.W[:, idx[o]]
        cw = np.cumsum(W, axis=1, dtype=np.int64)
        tot = cw[:, -1]
        r1 = (tot + 1) // 2
        r2 = tot // 2 + 1
        j1 = np.minimum((cw < r1[:, None]).sum(axis=1), len(sv) - 1)
        j2 = np.minimum((cw < r2[:, None]).sum(axis=1), len(sv) - 1)
        with np.errstate(invalid="ignore"):
            reps = 0.5 * (sv[j1] + sv[j2])
        reps[tot == 0] = np.nan
        lo, hi = self._ci(reps)
        return {"est": _fin(float(np.median(sv))), "lo": _fin(lo), "hi": _fin(hi)}

    def gmean(self, v) -> dict:
        v = np.asarray(v, dtype=float)
        ok = ~np.isnan(v)
        out = self.mean(np.where(ok, np.log(np.where(ok, v, 1.0)), np.nan))
        return {k: (None if x is None else _fin(math.exp(x)) if not isinstance(x, str) else x) for k, x in out.items()}

    def ratio_of_sums(self, a, b) -> dict:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        ok = ~(np.isnan(a) | np.isnan(b))
        if np.isinf(a[ok]).any():
            return {"est": "inf", "lo": None, "hi": None}
        W = self.W[:, ok].astype(np.float64)
        reps = (W @ a[ok]) / (W @ b[ok])
        lo, hi = self._ci(reps)
        return {"est": _fin(float(a[ok].sum() / b[ok].sum())), "lo": _fin(lo), "hi": _fin(hi)}


def strata_masks(cells: pd.DataFrame) -> dict:
    out = {"all": np.ones(len(cells), dtype=bool)}
    for K in sorted(cells["K"].unique()):
        out[f"K={K}"] = (cells["K"] == K).to_numpy()
    out["K>=2"] = (cells["K"] >= 2).to_numpy()   # K = 1: the independence estimate is exact
    out["M/N<1/4"] = (cells["f"] < 0.25).to_numpy()
    out["M/N>=1/4"] = (cells["f"] >= 0.25).to_numpy()
    return out


def summarise_policies(res: pd.DataFrame, cells: pd.DataFrame, B: int) -> dict:
    """res: long table for one regime; cells: cell table in the same cell order as res pivots."""
    keys = ["dataset", "query_id", "seed", "N"]
    order = cells[keys].apply(tuple, axis=1)
    piv = {}
    for metric in ("success", "retained", "ratio_q", "ratio_c", "ratio_c0", "ecs_c", "ecs_q", "checks"):
        w = res.pivot_table(index=keys, columns="policy", values=metric, aggfunc="first", dropna=False)
        piv[metric] = w.reindex(pd.MultiIndex.from_tuples(order, names=keys))
    policies = list(piv["ratio_c"].columns)
    out = {}
    for sname, mask in strata_masks(cells).items():
        if mask.sum() == 0:
            continue
        boot = ClusterBoot(cells.loc[mask, "cluster"].to_numpy(), B)
        block = {"n_cells": int(mask.sum()), "n_clusters": boot.n_clusters, "policies": {}}
        for p in policies:
            g = {m: piv[m][p].to_numpy()[mask] for m in piv}
            block["policies"][p] = {
                "success_mean": boot.mean(g["success"]),
                "retention_mean": boot.mean(g["retained"]),
                "ratio_c_median": boot.median(g["ratio_c"]),
                "ratio_q_median": boot.median(g["ratio_q"]),
                "ratio_c0_median": boot.median(g["ratio_c0"]),
                "ratio_c_gmean": boot.gmean(g["ratio_c"]),
                "ratio_q_gmean": boot.gmean(g["ratio_q"]),
                "share_ratio_c_le_1.25": boot.mean((g["ratio_c"] <= 1.25).astype(float)),
                "n_infinite_ecs": int(np.isinf(g["ratio_c"]).sum()),
            }
        out[sname] = block
    return out, piv


def paired_best(piv: dict, cells: pd.DataFrame, B: int, unit: str, candidates: list[str]) -> dict:
    """Best policy without M and paired comparisons with the others.

    Policies are ranked by the geometric mean over cells of ECS / ECS(oracle-M optimum); the
    median is reported too but ties at 1.0 for several policies, so it does not rank them."""
    ratio = piv[f"ratio_{unit}"]
    boot = ClusterBoot(cells["cluster"].to_numpy(), B)

    def gm(v):
        v = np.asarray(v, dtype=float)
        return math.inf if np.isinf(v).any() else float(np.exp(np.mean(np.log(v))))
    gmean = {p: gm(ratio[p].to_numpy()) for p in candidates}
    med = {p: float(np.median(ratio[p].to_numpy())) for p in candidates}
    ranking = sorted(candidates, key=lambda p: (gmean[p], med[p]))
    ecs = piv[f"ecs_{unit}"]

    def compare(best: str, others: list[str]) -> dict:
        a = ecs[best].to_numpy()
        comps = {}
        for p in others:
            b = ecs[p].to_numpy()
            with np.errstate(invalid="ignore", divide="ignore"):
                d = np.log(a) - np.log(b)
            d = np.where(np.isnan(d), 0.0, d)          # inf / inf counts as a tie
            win = np.where(a < b, 1.0, np.where(a > b, 0.0, 0.5))
            conv = (lambda x: x if (x is None or isinstance(x, str)) else _fin(math.exp(x)))
            comps[p] = {"gmean_cell_ratio_best_over_other": {k: conv(v) for k, v in boot.mean(d).items()},
                        "median_cell_ratio_best_over_other": {k: conv(v) for k, v in boot.median(d).items()},
                        "share_cells_best_cheaper": boot.mean(win),
                        "aggregate_ratio_best_over_other": boot.ratio_of_sums(a, b)}
        return comps

    best = ranking[0]
    classes = {"statistics (ind, rel)": (":ind", ":rel"), "measured at run time (samp, sampx, cnt)": (":samp", ":sampx", ":cnt"),
               "no estimate": (":none",)}
    by_class = {}
    for cname, suf in classes.items():
        cl = [p for p in ranking if p.endswith(suf)]
        if cl:
            by_class[cname] = {"best": cl[0], "gmean_ratio": gmean[cl[0]], "median_ratio": med[cl[0]],
                               "ranking_top5": [(p, gmean[p], med[p]) for p in cl[:5]]}
    class_best = [v["best"] for v in by_class.values()]
    return {"unit": unit, "rank_by": "geometric mean of ECS ratio (median second)", "best": best,
            "ranking": [(p, gmean[p], med[p]) for p in ranking], "comparisons": compare(best, ranking[1:]),
            "best_by_information_class": by_class,
            "class_best_comparisons": {b: compare(b, [o for o in class_best if o != b]) for b in class_best}}


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

FIG_POLICIES = [
    ("f95:oracle", "Fuse-95, true M"),
    ("minecs:ind", "Min-ECS, independence"),
    ("std:ind", "Standard, independence"),
    ("f95:ind", "Fuse-95, independence"),
    ("f95:rel", "Fuse-95, relation stats"),
    ("f95:samp", "Fuse-95, sampling"),
    ("f95:cnt", "Fuse-95, counting"),
    ("robust:ind", "Robust, independence"),
    ("fpE:ind", "Fixed point, independence"),
    ("bbht:none", "BBHT (benchmark), no M"),
    ("bbht0:none", "BBHT (original), no M"),
    ("fpE:none", "Fixed point, no M"),
]
K_COLORS = {1: "#0072B2", 2: "#E69F00", 3: "#009E73", 4: "#CC79A7", 5: "#56B4E9"}   # Okabe-Ito
K_MARKERS = {1: "o", 2: "s", 3: "D", 4: "^", 5: "v"}


def make_figure(summ: dict, out_dir: Path, policies: list[tuple[str, str]], regimes: list[str]) -> list[str]:
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_unknownM"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
    titles = {"clean": "Noiseless", "low": "p2 = 1e-5", "medium": "p2 = 1e-4"}
    fig, axes = plt.subplots(1, len(regimes), figsize=(7.16, 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    ypos = np.arange(len(policies))[::-1]
    offs = {K: (K - 3) * 0.13 for K in range(1, 6)}
    xmin, xmax = math.inf, 0.0
    for ax, reg in zip(axes, regimes):
        for i, (p, _) in enumerate(policies):
            for K in range(1, 6):
                st = summ[reg].get(f"K={K}")
                if st is None or p not in st["policies"]:
                    continue
                d = st["policies"][p]["ratio_c_gmean"]
                est, lo, hi = d["est"], d["lo"], d["hi"]
                if est is None or isinstance(est, str):
                    continue
                lo = est if (lo is None or isinstance(lo, str)) else lo
                hi = est if (hi is None or isinstance(hi, str)) else hi
                y = ypos[i] + offs[K]
                ax.plot([lo, hi], [y, y], color=K_COLORS[K], lw=0.8, alpha=0.8, solid_capstyle="butt")
                ax.plot(est, y, K_MARKERS[K], color=K_COLORS[K], ms=3.2, mec="white", mew=0.3,
                        label=f"K = {K}" if (i == 0 and ax is axes[0]) else None)
                xmin, xmax = min(xmin, lo, est), max(xmax, hi, est)
            pa = summ[reg]["all"]["policies"].get(p)
            if pa is not None and not isinstance(pa["ratio_c_gmean"]["est"], str) and pa["ratio_c_gmean"]["est"]:
                ax.plot(pa["ratio_c_gmean"]["est"], ypos[i], "|", color="black", ms=8, mew=1.0,
                        label="All cells" if (i == 0 and ax is axes[0]) else None)
        ax.axvline(1.0, color="0.45", lw=0.6, ls=(0, (3, 2)))
        for yy in ypos:
            ax.axhline(yy - 0.5, color="0.9", lw=0.4, zorder=0)
        ax.set_xscale("log")
        ax.set_title(titles.get(reg, reg), fontsize=8)
        ax.set_xlabel("ECS / ECS of oracle-M optimum\n(geometric mean, 95% CI)")
        ax.grid(axis="x", which="major", color="0.92", lw=0.4)
        ax.tick_params(axis="y", length=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes:
        ax.set_xlim(max(0.3, xmin / 1.3), xmax * 1.3)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([lab for _, lab in policies])
    axes[0].set_ylim(-0.7, len(policies) - 0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    paths = []
    for ext in ("png", "pdf"):
        p = out_dir / f"{PREFIX}fig_ecs_ratio.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        paths.append(str(p))
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return _fin(float(o))
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="seed 11 only, small circuits, B = 1000")
    ap.add_argument("--out-dir", default=str(ROOT / "analysis" / "results"))
    ap.add_argument("--boot", type=int, default=None, help="bootstrap resamples (default 10000; 1000 with --quick)")
    ap.add_argument("--reuse-circuits", action="store_true",
                    help="reuse unknownM_circuits.csv / unknownM_circuit_parts.json from --out-dir if present")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    B = args.boot or (1000 if args.quick else 10000)

    cells, source = load_cells(args.quick)
    n_all = len(cells)
    n_m0 = int((cells["M"] <= 0).sum())
    cells = cells[cells["M"] > 0].reset_index(drop=True)
    log(f"{len(cells)} cells from {source} ({n_m0} with M = 0 excluded)")

    # 1. circuits
    cpath, ppath = out_dir / f"{PREFIX}circuits.csv", out_dir / f"{PREFIX}circuit_parts.json"
    if args.reuse_circuits and cpath.exists() and ppath.exists():
        parts_json = json.loads(ppath.read_text())
        circ = {"ctrl": pd.read_csv(cpath), "parts": pd.DataFrame(parts_json["parts"]),
                "iqft": {int(k): v for k, v in parts_json["iqft"].items()}}
        log("circuits reused from " + str(cpath))
    else:
        circ = measure_circuits(args.quick, cells)
        circ["ctrl"].to_csv(cpath, index=False)
        ppath.write_text(json.dumps({"parts": circ["parts"].to_dict("records"),
                                     "iqft": {str(k): v for k, v in circ["iqft"].items()}}, indent=1))
    ct = circuit_tables(circ, cells)

    # 2. verification
    ver = verify(args.quick)

    # 3. calibration of the factor intervals (leave one query number out, both datasets)
    kap, kap_info = {}, {}
    for e, col in (("ind", "M_ind"), ("rel", "M_rel")):
        kap[e], kap_info[e] = loqo_kappa(cells, col)
    log("kappa: " + ", ".join(f"{e} {kap_info[e]['kappa_all_queries']:.2f} (held-out coverage "
                              f"{kap_info[e]['heldout_coverage']:.2f})" for e in kap))

    # 4. evaluation
    rows, trows, extras = [], [], []
    fp_used: set = set()
    for regime in U.REGIMES:
        t1 = time.time()
        for r in cells.itertuples():
            a, b, c, d = evaluate_cell(r, regime, kap, ct["per_cell"][r.Index], circ["iqft"])
            rows += a
            trows += b
            extras.append(c)
            fp_used.update(d)
        log(f"evaluated regime {regime.name} in {time.time() - t1:.0f}s")
    res = pd.DataFrame(rows)
    tres = pd.DataFrame(trows)
    ext = pd.DataFrame(extras)
    fp_check = check_fixed_point_plans(fp_used)
    log(f"fixed-point plans checked: {fp_check}")

    # 5. statistics
    summ, pivs = {}, {}
    for regime in U.REGIMES:
        summ[regime.name], pivs[regime.name] = summarise_policies(res[res["regime"] == regime.name], cells, B)
        log(f"bootstrap done for regime {regime.name}")
    cand = [p for p in pivs["clean"]["ratio_c"].columns if not p.endswith(":oracle")]
    cand_noG = [p for p in cand if not p.endswith(":cntG")]
    best = {reg: {u: paired_best(pivs[reg], cells, B, u, cand_noG) for u in ("c", "q")} for reg in pivs}
    # the paper's estimator-based Fuse-95 and the benchmark's adaptive schedule against the oracle-M plan
    log("best without M: " + "; ".join(f"{reg} c:{best[reg]['c']['best']} q:{best[reg]['q']['best']}" for reg in best))

    # estimator accuracy (cluster bootstrap over cells; random estimators averaged exactly)
    est_summary = {}
    for regime in U.REGIMES:
        ex = ext[ext["regime"] == regime.name].reset_index(drop=True)
        boot = ClusterBoot(ex["dataset"] + ":" + ex["query_id"], B)
        blk = {}
        for e in ("ind", "rel", "samp", "cnt", "cntG"):
            if f"{e}_mean_log_err" not in ex:
                continue
            blk[e] = {k2: boot.mean(ex[f"{e}_{k2}"]) for k2 in ("mean_log_err", "mean_abs_log_err", "p_within_2x", "coverage",
                                                                   "mean_width_factor")}
        est_summary[regime.name] = blk
    clean_ex = ext[ext["regime"] == "clean"].reset_index(drop=True)
    bootc = ClusterBoot(cells["cluster"], B)
    rel_bias = {
        "mean_M_minus_relation_estimate": bootc.mean(cells["M"] - cells["M_rel_raw"]),
        "mean_log_relation_estimate_over_M": bootc.mean(np.log(cells["M_rel_raw"] / cells["M"])),
        "mean_M_minus_expected_under_construction": bootc.mean(cells["M"] - cells["E_M_construction"]),
        "by_N": {}}
    ind_bias = {"mean_log_independence_estimate_over_M": bootc.mean(np.log(np.maximum(cells["M_ind_raw"], 1e-9) / cells["M"])),
                "share_underestimates": bootc.mean((cells["M_ind_raw"] < cells["M"]).astype(float)), "by_K": {}}
    for N in sorted(cells["N"].unique()):
        g = cells[cells["N"] == N]
        rel_bias["by_N"][int(N)] = {
            "cells": int(len(g)), "mean_M": float(g["M"].mean()), "mean_relation_estimate": float(g["M_rel_raw"].mean()),
            "mean_expected_M_under_construction": float(g["E_M_construction"].mean()),
            "mean_ratio_M_over_relation_estimate": float((g["M"] / g["M_rel_raw"]).mean()),
            "mean_ratio_expected_over_relation_estimate": float((g["E_M_construction"] / g["M_rel_raw"]).mean()),
            "forced_matches": int(U.forced_matches(int(N), 100))}
    for K in sorted(cells["K"].unique()):
        g = cells[cells["K"] == K]
        ind_bias["by_K"][int(K)] = {"cells": int(len(g)), "mean_M": float(g["M"].mean()),
                                    "mean_independence_estimate": float(g["M_ind_raw"].mean()),
                                    "median_ratio_estimate_over_M": float((g["M_ind_raw"] / g["M"]).median())}

    # counting with other numbers of precision qubits (medians, no bootstrap)
    tsum = {}
    if len(tres):
        for (reg, t, p), g in tres.groupby(["regime", "t", "planner"]):
            d = tsum.setdefault(reg, {}).setdefault(int(t), {})
            d[p] = {"cells": int(len(g)), "median_ratio_c": float(g["ratio_c"].median()),
                    "median_ratio_q": float(g["ratio_q"].median()), "mean_retention": float(g["retained"].mean())}
        hind = {}
        for (reg, p), g in tres.groupby(["regime", "planner"]):
            # best t per N in hindsight (optimistic): per N choose the t with the lowest median ratio
            parts = []
            for N, gn in g.groupby("N"):
                tbest = gn.groupby("t")["ratio_c"].median().idxmin()
                parts.append(gn[gn["t"] == tbest])
            hb = pd.concat(parts)
            hind.setdefault(reg, {})[p] = {"median_ratio_c": float(hb["ratio_c"].median()),
                                           "t_by_N": {int(N): int(gn["t"].iloc[0]) for N, gn in hb.groupby("N")}}
        tsum["best_t_per_N_in_hindsight"] = hind

    # legacy consistency check: Fuse-95 with the independence estimate, noiseless
    clean = res[res["regime"] == "clean"]
    legacy = {"fuse95_independence_retention_clean": float(clean[clean["policy"] == "f95:ind"]["retained"].mean()),
              "cells": int((clean["policy"] == "f95:ind").sum()),
              "first_submission_analysis": "0.5875 (Cleveland, 240 cells) and 0.5792 (Statlog, 240 cells); 280/480 = 0.5833"}
    # the specification's C_total with unpriced verification makes k = 0 optimal
    c0deg = {reg: {"share_cells_k0_minimises_spec_ecs": float((ext[ext["regime"] == reg]["k_c0_unconstrained"] == 0).mean()),
                   "share_cells_c_optimum_k0": float((ext[ext["regime"] == reg]["ref_k_c"] == 0).mean()),
                   "share_cells_q_optimum_k0": float((ext[ext["regime"] == reg]["ref_k_q"] == 0).mean())}
             for reg in ext["regime"].unique()}
    # cross-check with the v3 benchmark, when its raw results exist
    cross = {"status": "output/raw_results/raw_results.csv not found"}
    if RAW_RESULTS.exists():
        try:
            raw = pd.read_csv(RAW_RESULTS, usecols=lambda c: c in {"dataset", "query_id", "seed", "N", "method", "noise_level",
                                                                   "missingness", "clean_success_probability", "M"})
            sel = raw[(raw["method"] == "standard_grover") & (raw["noise_level"] == "clean") & (raw["missingness"] == 0)]
            sel = sel.drop_duplicates(["dataset", "query_id", "seed", "N"])
            mine = ext[ext["regime"] == "clean"][["dataset", "query_id", "seed", "N", "p_baseline", "M"]]
            j = mine.merge(sel, on=["dataset", "query_id", "seed", "N"], suffixes=("", "_bench"))
            cross = {"status": "compared", "cells_matched": int(len(j)),
                     "max_abs_diff_standard_success": float((j["p_baseline"] - j["clean_success_probability"]).abs().max()) if len(j) else None,
                     "cells_with_different_M": int((j["M"] != j["M_bench"]).sum()) if "M_bench" in j else None}
        except Exception as exc:  # the benchmark format may change; the check is optional
            cross = {"status": f"not compared: {exc}"}

    # 6. outputs
    res_out = res.copy()
    for c in ("success", "retained", "ecs_q", "ecs_c", "ecs_c0", "checks", "calls", "ratio_q", "ratio_c", "ratio_c0", "f"):
        res_out[c] = res_out[c].astype(float).map(lambda v: float(f"{v:.6g}") if math.isfinite(v) else v)
    res_out.to_csv(out_dir / f"{PREFIX}cells.csv", index=False)
    if len(tres):
        tres.to_csv(out_dir / f"{PREFIX}counting_t.csv", index=False, float_format="%.6g")
    est_cols = ["dataset", "query_id", "K", "seed", "N", "M", "M_full", "N_full", "f", "M_ind_raw", "M_ind", "M_rel_raw", "M_rel",
                "E_M_construction", "group"]
    est = cells[est_cols].copy()
    est["kappa_ind"] = [kap["ind"][g] for g in est["group"]]
    est["kappa_rel"] = [kap["rel"][g] for g in est["group"]]
    ce = clean_ex.set_index(["dataset", "query_id", "seed", "N"])
    for e in ("samp", "cnt"):
        for k2 in ("mean_m_hat", "mean_abs_log_err", "coverage"):
            est[f"{e}_{k2}_clean"] = [ce.loc[(a, b, c, d), f"{e}_{k2}"] for a, b, c, d in
                                      zip(est["dataset"], est["query_id"], est["seed"], est["N"])]
    est.to_csv(out_dir / f"{PREFIX}estimators.csv", index=False, float_format="%.6g")
    ext.to_csv(out_dir / f"{PREFIX}cell_references.csv", index=False, float_format="%.6g")
    fig_paths = make_figure(summ, out_dir, FIG_POLICIES, [r.name for r in U.REGIMES])

    ctrl = ct["ctrl"]
    ctrl_summary = {
        "cells_compiled": ctrl[["dataset", "query_id", "N", "K"]].to_dict("records"),
        "structured_ratio_equal_width_w": {"mean": float(ctrl["r_struct_w"].mean()), "min": float(ctrl["r_struct_w"].min()),
                                           "max": float(ctrl["r_struct_w"].max())},
        "structured_ratio_nominal_w": {"mean": float(ctrl["r_struct_nominal_w"].mean()),
                                       "min": float(ctrl["r_struct_nominal_w"].min()), "max": float(ctrl["r_struct_nominal_w"].max())},
        "structured_ratio_applied_by_K": ct["struct_by_K"],
        "generic_control_ratio_w": ({f"N={int(r.N)},K={int(r.K)}": float(r.r_generic_w) for r in ctrl.dropna(subset=["r_generic_w"]).itertuples()}
                                    if "r_generic_w" in ctrl else {}),
        "generic_compile_seconds": ({f"N={int(r.N)},K={int(r.K)}": float(r.t_generic_s) for r in ctrl.dropna(subset=["r_generic_w"]).itertuples()}
                                    if "r_generic_w" in ctrl else {}),
        "structured_equals_generic_max_abs_entry_diff": (float(ctrl["struct_vs_generic_maxdiff"].max())
                                                         if "struct_vs_generic_maxdiff" in ctrl else None),
        "idle_qubit_effect_mean_Gidle_over_G": float((ctrl["Gidle_w"] / ctrl["G_w"]).mean()),
        "idle_qubit_effect_min_Gidle_over_G": float((ctrl["Gidle_w"] / ctrl["G_w"]).min()),
    }
    ylc_cost = (ext[ext["regime"] == "clean"]["C_ylc"] / ext[ext["regime"] == "clean"]["C_it"])
    summary = {
        "settings": {"quick": args.quick, "bootstrap_B": B, "rng": f"numpy default_rng({SEED}), fresh per subset",
                     "clusters": "(dataset, query) pairs", "interval_level": U.LEVEL, "alpha_cx": U.ALPHA,
                     "regimes": [{"name": r.name, "p2": r.p2, "p1": r.p1_eff, "readout": r.pro} for r in U.REGIMES],
                     "cell_costs_source": source, "counting_t_rule": "t = ceil(n/2) + 1",
                     "sampling_m_rule": "m = ceil(sqrt N)", "fp95_delta_squared": U.FP95_DELTA ** 2,
                     "units": {"q": "oracle calls; every iterate and every record check counts 1; a run costs k + 1",
                               "c": "k C_it + 2n + C_oracle per run (record check priced as one compiled oracle call); "
                                    "sampling checks C_oracle each; counting (2^t - 1) C_cg + C_iqft + n + 2t",
                               "c0": "specification C_total = k C_it + 2n per run, record checks unpriced"},
                     "notes": ["independence uses per-predicate prevalences on the searched records (SPEC); computing them "
                               "classically needs K N record checks, which this study does not charge (it assumes maintained "
                               "attribute statistics); for K = 1 the estimate equals M exactly, so the K>=2 stratum is the "
                               "informative one",
                               "relation statistics need only whole-table selectivities, but the benchmark forces up to 3 "
                               "matches into each subset, so they underestimate M (relation_statistics_bias)",
                               "unit c prices a classical record check as one compiled oracle call; unit c0 leaves checks "
                               "unpriced, which makes k = 0 the c0 optimum in every cell (spec_cost_degeneracy)"],
                     "reference": "ratio_u = ECS_u / min_k ECS_u(k; true M, same regime) for u in {q, c}; "
                                  "ratio_c0 uses the c-optimal k"},
        "cells": {"evaluated": int(len(cells)), "listed": int(n_all), "excluded_M_zero": n_m0,
                  "by_K": {int(k): int(v) for k, v in cells["K"].value_counts().sort_index().items()},
                  "share_M_over_N_ge_quarter": float((cells["f"] >= 0.25).mean())},
        "controlled_iteration": ctrl_summary,
        "fixed_point_iterate": {"mean_C_ylc_over_C_it": float(ylc_cost.mean()), "max_C_ylc_over_C_it": float(ylc_cost.max()),
                                "additivity_check": ct["additivity"],
                                "angle_dependence_max_gate_count_difference": ct["angle_dependence_max_gates"]},
        "inverse_qft": circ["iqft"],
        "verification": {**ver, "fixed_point_plans_used": fp_check},
        "kappa": {e: {"by_held_out_query": kap[e], **kap_info[e]} for e in kap},
        "estimators": est_summary,
        "relation_statistics_bias": rel_bias,
        "independence_bias": ind_bias,
        "policies": summ,
        "best_without_M": best,
        "counting_precision_sensitivity": tsum,
        "legacy_check": legacy,
        "spec_cost_degeneracy": c0deg,
        "benchmark_cross_check": cross,
        "figure": fig_paths,
        "runtime_seconds": time.time() - T0,
    }
    (out_dir / f"{PREFIX}summary.json").write_text(json.dumps(jsonable(summary), indent=1))
    log(f"wrote {out_dir / (PREFIX + 'summary.json')}")


if __name__ == "__main__":
    main()
