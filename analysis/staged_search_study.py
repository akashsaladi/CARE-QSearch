#!/usr/bin/env python3
"""Staged (nested) amplitude amplification over conjunctive clinical predicates.

Inside one coherent oracle the order of conjunctive predicates cannot change the
gate count, because every predicate is computed and uncomputed on every branch.
Which predicates are amplified first does change the cost of staged amplitude
amplification (nested search; a two-level case of variable-time amplitude
amplification).  For every benchmark cell this script

  1. checks the closed-form success of staged plans (src/staged.py) against exact
     N-dimensional state-vector simulation: the reflection form for every plan and
     several iteration vectors, explicit matrices (A_0 = H^n, R_0, O_i, A_i and
     A_i^T multiplied out) for the same vectors when N <= 64 and for the selected
     plans when N >= 128, and Qiskit (Aer statevector) simulation of the actual
     circuits for N = 8 and 16;
  2. enumerates every ordered partition of the K predicates into at most three
     stages and every k_i in 0..k_max, k_max = ceil(pi/4 sqrt N) + 1, and evaluates
     success, compositional cost (C = n1q + 10 CX), CX, serial depth and noise
     exactly (vectorised brute force, no pruning);
  3. picks plans under three objectives: minimum expected cost to the first
     verified hit, ECS = C / P, with P >= 0.5 (the SPEC's Fuse rule); the same
     without the P >= 0.5 floor; minimum cost subject to P >= 0.95 x the best
     single-stage success.  Two information regimes: oracle (true |S_i|) and
     realistic (exact per-predicate counts, independence product for joint counts;
     plans chosen with the estimates and evaluated on the true sets).  Cost model B
     (compiled bitmap blocks), model A (attribute comparators), two sensitivity
     variants of model B, and the SPEC noise model at p2 = 1e-5 and 1e-4;
  4. compares the best single-stage plan (k_opt and the optimal k), the best staged
     plan and plans whose first stage is chosen by four rules, with query-level
     cluster bootstrap CIs (B = 10000, numpy default_rng(20261208)).

Usage (repository root):
  python analysis/staged_search_study.py [--quick] [--out-dir DIR] [--workers 1]
                                         [--boot B] [--skip-qiskit] [--n-values 8,16]
Inputs: analysis/results/cell_costs.csv and the two data files (src.cells.iter_cells).
Outputs, all in --out-dir (default analysis/results):
  staged_cells.csv           model B, clean: one row per cell x regime x objective
  staged_cells_all.csv.gz    every configuration and method (long format)
  staged_rules.csv           first-stage choices of the rules and the optimum
  staged_verification.csv    per-cell maxima of |formula - simulation| and cost checks
  staged_qiskit_check.csv    Qiskit statevector check of the explicit circuits
  staged_summary.json        every number quoted
  staged_fig_ecs_by_K.png / .pdf
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # the machine is shared: one BLAS thread per process

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import staged as S  # noqa: E402

COST_TABLE = ROOT / "analysis" / "results" / "cell_costs.csv"
BOOT_SEED = 20261208
NOISE = {"clean": (0.0, 0.0), "p2=1e-5": (1e-5, 0.005), "p2=1e-4": (1e-4, 0.01)}  # (p2, readout); p1 = p2/10
MODEL_NOISE = [("B", "clean"), ("B", "p2=1e-5"), ("B", "p2=1e-4"),
               ("A", "clean"), ("A", "p2=1e-5"), ("A", "p2=1e-4"),
               ("B_diffcal", "clean"), ("B_compiled", "clean")]
MODELS = ["B", "A", "B_diffcal", "B_compiled"]
REGIMES = ["oracle", "realistic"]
OBJECTIVES = ["ecs", "ecs_free", "fixed"]
RULES = ["rule_firstorder", "rule_rarity", "rule_cost", "rule_care"]
RULE_COL = {"rule_firstorder": "j_firstorder", "rule_rarity": "j_rarity", "rule_cost": "j_cost", "rule_care": "j_care"}
METHODS = ["single_kopt", "single_best", "staged_best", *RULES, "best_singleton_first", "firstorder_planner"]
P_FLOOR = 1e-12
EXPLICIT_ALL_MAX_N = 64     # explicit matrices for every tested (plan, k) up to this N
EXPLICIT_TARGETS_MAX = 8    # selected plans checked with explicit matrices for larger N
TIE_REL = 1e-9              # relative tolerance for near-ties between plans


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------

def _split(v) -> list[int]:
    return [int(x) for x in str(v).split("|")]


def mark_tables(rows: pd.DataFrame) -> tuple[dict, dict]:
    """Compiled flag-marking costs for prefixes of L < K flags (model B) and all L (model A).

    Model B uses the width of the staged circuit: n index qubits and K flags, so a
    mark on L flags has n + K - L idle qubits (B_mark in cell_costs.csv is L = K).
    Model A uses idle = 8, as src.circuits.attribute_oracle_counts does.
    """
    from src import circuits as C

    mb, ma = {}, {}
    for (n, K) in sorted(set(zip(rows["n"].astype(int), rows["K"].astype(int)))):
        for L in range(2, K):
            key = (L, n + K - L)
            if key not in mb:
                mb[key] = C.mark_flags_counts(L, idle=n + K - L)
    for L in range(1, int(rows["K"].max()) + 1):
        ma[L] = C.mark_flags_counts(L, idle=8)
    return mb, ma


def make_record(cell: dict, row: pd.Series, mb: dict, ma: dict) -> dict:
    from src.query_generator import estimate_predicate_gate_cost, evaluate_condition

    sub, conds, N = cell["sub"], cell["conditions"], int(cell["N"])
    K, n = len(conds), int(row["n"])
    assert 2 ** n == N
    T = np.zeros((K, N), dtype=bool)
    for j, c in enumerate(conds):
        T[j] = evaluate_condition(sub, c).to_numpy(dtype=bool)
    t = T.sum(1).astype(int)
    marked = sorted(int(i) for i in cell["marked"])
    # consistency with the shared cost table and with the benchmark's marked set
    assert list(t) == _split(row["true_counts"]), (cell["query_id"], N, list(t), row["true_counts"])
    assert int(row["M"]) == len(marked) == int(T.all(0).sum())
    assert marked == _split(row["marked"]) == np.flatnonzero(T.all(0)).tolist()
    full = (1 << K) - 1
    s = t / N
    sizes_true, sizes_est = {}, {}
    for mask in range(1, full + 1):
        mem = S.mask_members(mask)
        sizes_true[mask] = int(T[mem].all(0).sum())
        if len(mem) == 1:
            sizes_est[mask] = float(t[mem[0]])          # per-predicate count (attribute statistics)
        else:
            hi = N - 1 if mask == full else N           # SPEC: M_hat = clip(round(N prod s_j), 1, N - 1)
            sizes_est[mask] = float(min(max(round(N * float(np.prod(s[mem]))), 1), hi))

    def blk(prefix: str, j: int | None = None) -> S.Block:
        if j is None:
            return S.Block(row[f"{prefix}_cx"], row[f"{prefix}_oneq"], row[f"{prefix}_depth"])
        return S.Block(_split(row[f"{prefix}_cx"])[j], _split(row[f"{prefix}_oneq"])[j],
                       _split(row[f"{prefix}_depth"])[j])

    def cblk(c: dict) -> S.Block:
        return S.Block(c["cx"], c["oneq"], c["depth"])

    zref, diff = blk("B_zref"), blk("B_diff")
    phase = [blk("B_phase", j) for j in range(K)]
    flag = [blk("B_flag", j) for j in range(K)]
    cmp_ = [blk("A_cmp", j) for j in range(K)]
    oracles = {m: {} for m in MODELS}
    for mask in range(1, full + 1):
        mem = S.mask_members(mask)
        L = len(mem)
        if L == 1:
            ob = phase[mem[0]]                          # direct phase block, no flag
        else:
            ob = blk("B_mark") if L == K else cblk(mb[(L, n + K - L)])
            for j in mem:
                ob = ob + flag[j].scale(2.0)            # compute and uncompute
        oa = cblk(ma[L])
        for j in mem:
            oa = oa + cmp_[j].scale(2.0)
        oracles["B"][mask] = ob
        oracles["B_diffcal"][mask] = ob
        oracles["A"][mask] = oa
    comp_full = oracles["B"][full]
    compiled_full = blk("B_oracle")
    rho = ((compiled_full.cx / comp_full.cx, compiled_full.oneq / comp_full.oneq,
            compiled_full.depth / comp_full.depth) if K >= 2 else (1.0, 1.0, 1.0))
    for mask, ob in oracles["B"].items():
        if len(S.mask_members(mask)) >= 2:
            oracles["B_compiled"][mask] = S.Block(ob.cx * rho[0], ob.oneq * rho[1], ob.depth * rho[2])
        else:
            oracles["B_compiled"][mask] = ob
    zrefs = {"B": zref, "A": zref, "B_compiled": zref,
             # H R_0 H then costs exactly B_diff, so m = 1 reproduces the SPEC single-stage formula
             "B_diffcal": S.Block(zref.cx, diff.oneq - 2 * n, diff.depth - 2)}
    a_or = blk("A_oracle")
    a_comp = oracles["A"][full]
    c_single_B = [oracles["B"][1 << j].weighted for j in range(K)]
    c_single_A = [oracles["A"][1 << j].weighted for j in range(K)]
    return {
        "dataset": cell["dataset"], "query_id": cell["query_id"], "K": K, "seed": int(cell["seed"]), "N": N,
        "n": n, "M": len(marked), "labels": [c.label() for c in conds], "T": T, "t": t.tolist(),
        "s": s.tolist(), "G": [estimate_predicate_gate_cost(c)["G"] for c in conds],
        "sizes_true": sizes_true, "sizes_est": sizes_est, "M_hat": sizes_est[full],
        "oracles": oracles, "zrefs": zrefs, "diff": diff, "comp_full": comp_full, "compiled_full": compiled_full,
        "A_oracle_check": (a_or.cx - a_comp.cx, a_or.oneq - a_comp.oneq, a_or.depth - a_comp.depth),
        "diff_cx_minus_zref_cx": diff.cx - zref.cx,
        "cost_ratio_min_B": min(c_single_B) / comp_full.weighted if K >= 2 else math.nan,
        "cost_ratio_min_A": min(c_single_A) / a_comp.weighted if K >= 2 else math.nan,
    }


# --------------------------------------------------------------------------
# per-cell planner
# --------------------------------------------------------------------------

def _scores(P: np.ndarray, W: np.ndarray, objective: str, target: float) -> np.ndarray:
    """Objective value of every (plan, k) entry; inf where the entry is not allowed."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if objective == "ecs":          # SPEC Fuse: minimum C/P subject to P >= 0.5
            return np.where(P >= 0.5 - 1e-12, W / np.maximum(P, 1e-300), np.inf)
        if objective == "ecs_free":     # minimum C/P, no success floor
            return np.where(P > P_FLOOR, W / np.maximum(P, 1e-300), np.inf)
        if objective == "fixed":        # minimum C subject to P >= 0.95 x best single-stage P
            return np.where(P >= target - 1e-12, W, np.inf)
    raise ValueError(objective)


def _argbest(score: np.ndarray, P: np.ndarray, ix: np.ndarray | None, prefer_high_p: bool) -> int:
    """Flat index of the best entry over ``ix`` (all if None); -1 if none is allowed.

    Near-ties (relative 1e-9) go to the higher P when ``prefer_high_p`` and then to the
    earliest entry, i.e. fewest stages and smallest k: a plan whose extra stage has
    k = 0 never displaces the equivalent plan with fewer stages.
    """
    sc = score if ix is None else score[ix]
    if sc.size == 0:
        return -1
    b = float(sc.min())
    if not math.isfinite(b):
        return -1
    cand = np.flatnonzero(sc <= b + TIE_REL * abs(b))
    if prefer_high_p and cand.size > 1:
        p = (P if ix is None else P[ix])[cand]
        cand = cand[p >= p.max() - 1e-12]
    c = int(cand[0])
    return c if ix is None else int(ix[c])


def process_cell(rec: dict, verify: bool = True) -> dict:
    N, n, K, M = rec["N"], rec["n"], rec["K"], rec["M"]
    full = (1 << K) - 1
    plans = S.ordered_partitions(K)
    kmax = S.kmax_for(N)
    # ---- success tables (independent of the cost model) ----
    Pt_l, Pe_l, pid_l, kv_l, offsets = [], [], [], [], [0]
    for p, plan in enumerate(plans):
        pm = S.prefix_masks(plan)
        m = len(pm)
        Pt_l.append(S.success_grid(N, [rec["sizes_true"][u] for u in pm], kmax).ravel())
        Pe_l.append(S.success_grid(N, [rec["sizes_est"][u] for u in pm], kmax).ravel())
        kv = np.indices((kmax + 1,) * m).reshape(m, -1).T
        pad = np.full((kv.shape[0], 3), -1, dtype=np.int16)
        pad[:, :m] = kv
        kv_l.append(pad)
        pid_l.append(np.full(kv.shape[0], p, dtype=np.int32))
        offsets.append(offsets[-1] + kv.shape[0])
    Pt, Pe = np.concatenate(Pt_l), np.concatenate(Pe_l)
    pid, kv = np.concatenate(pid_l), np.concatenate(kv_l)
    del Pt_l, Pe_l, pid_l, kv_l
    m_eff = (kv >= 1).sum(1)
    first_mask = np.array([S.block_mask(pl[0]) for pl in plans])[pid]
    first_single = np.array([len(pl[0]) == 1 for pl in plans])[pid] & (kv[:, 0] >= 1)
    idx_single = np.arange(offsets[0], offsets[1])
    idx_first = ({j: np.flatnonzero((first_mask == (1 << j)) & (kv[:, 0] >= 1)) for j in range(K)}
                 if K >= 2 else {})
    del first_mask
    s = np.array(rec["s"])
    frac_true, frac_est = M / N, rec["M_hat"] / N
    labels = [S.plan_label(pl) for pl in plans]
    base = {"dataset": rec["dataset"], "query_id": rec["query_id"], "K": K, "seed": rec["seed"], "N": N,
            "n": n, "M": M}
    kopt = {"oracle": min(S.single_stage_kopt(N, M), kmax), "realistic": min(S.single_stage_kopt(N, rec["M_hat"]), kmax)}
    picks: list[dict] = []
    rules: list[dict] = []
    keep: dict = {}
    sel_targets: list[tuple[int, tuple]] = []
    for model in MODELS:
        oracles, zref = rec["oracles"][model], rec["zrefs"][model]
        grids = [S.count_grid(n, [oracles[u] for u in S.prefix_masks(pl)], zref, kmax) for pl in plans]
        cx = np.concatenate([g["cx"].ravel() for g in grids])
        oq = np.concatenate([g["oneq"].ravel() for g in grids])
        dp = np.concatenate([g["depth_total"].ravel() for g in grids])
        nr = np.concatenate([g["nref"].ravel() for g in grids])
        nh = np.concatenate([g["nh"].ravel() for g in grids]) if model == "B" else None
        del grids
        W = oq + S.ALPHA * cx + n
        if model in ("B", "A", "B_diffcal"):
            keep[model] = {"cx": cx, "oq": oq, "W": W, "nref": nr, "nh": nh}
        # ---- first-stage rules (exact marginal counts and compiled block costs) ----
        if K >= 2:
            c_single = np.array([oracles[1 << j].weighted for j in range(K)])
            c_full, c_ref = oracles[full].weighted, zref.weighted
            choice = {"rule_firstorder": S.argmin_first(S.first_order_scores(s, c_single, c_full, c_ref)),
                      "rule_rarity": S.argmin_first(s),
                      "rule_cost": S.argmin_first(c_single),
                      "rule_care": S.care_choice(s, rec["G"], rec["labels"])}
            ja = choice["rule_firstorder"]
            fo_ratio = S.first_order_ratio(float(s[ja]), float(c_single[ja]), c_full, c_ref, n)

        def row(i: int, method: str, j: int, noise: str, regime: str, objective: str, selP, Ptn, target, pstar) -> dict:
            r = dict(base, model=model, noise=noise, regime=regime, objective=objective, method=method, j=j)
            if i < 0:
                r.update(feasible=False, plan="", ks="", m=0, m_eff=0, first_single=False, P_pred=math.nan,
                         P_true=math.nan, C=math.nan, cx=math.nan, oneq=math.nan, depth=math.nan, nref=math.nan,
                         ECS=math.nan, ECS_cx=math.nan)
            else:
                p = int(pid[i])
                m = len(plans[p])
                pt = float(Ptn[i])
                r.update(feasible=True, plan=labels[p], ks=",".join(str(int(x)) for x in kv[i, :m]), m=m,
                         m_eff=int(m_eff[i]), first_single=bool(first_single[i]), P_pred=float(selP[i]), P_true=pt,
                         C=float(W[i]), cx=float(cx[i]), oneq=float(oq[i]), depth=float(dp[i]), nref=float(nr[i]),
                         ECS=float(W[i]) / max(pt, P_FLOOR), ECS_cx=float(cx[i]) / max(pt, P_FLOOR))
            r.update(target_pred=target, Pstar_true=pstar)
            return r

        for noise in [nz for (mm, nz) in MODEL_NOISE if mm == model]:
            p2, ro = NOISE[noise]
            if p2 > 0:
                logL = S.log_survival_from_totals(cx, oq, n, p2)
                Ptn = S.noisy_success(Pt, logL, frac_true, n, ro)
                Pen = S.noisy_success(Pe, logL, frac_est, n, ro)
                del logL
            else:
                Ptn, Pen = Pt, Pe
            pstar_true = float(Ptn[idx_single].max())
            for objective in OBJECTIVES:
                pf = objective == "fixed"
                jstar = -1
                if K >= 2:
                    # optimum first predicate j* with oracle information (true sets, true success)
                    sc_true = _scores(Ptn, W, objective, 0.95 * pstar_true)
                    vals = []
                    for j in range(K):
                        i = _argbest(sc_true, Ptn, idx_first[j], pf)
                        vals.append(float(sc_true[i]) if i >= 0 else math.inf)
                    if np.isfinite(vals).any():
                        jstar = S.argmin_first(vals)
                    i_best = _argbest(sc_true, Ptn, None, pf)
                    i_one = _argbest(sc_true, Ptn, idx_single, pf)
                    rules.append(dict(base, model=model, noise=noise, objective=objective,
                                      j_firstorder=choice["rule_firstorder"], j_rarity=choice["rule_rarity"],
                                      j_cost=choice["rule_cost"], j_care=choice["rule_care"], j_star=jstar,
                                      vals="|".join(f"{v:.10g}" for v in vals),
                                      best_any=float(sc_true[i_best]) if i_best >= 0 else math.inf,
                                      best_single=float(sc_true[i_one]) if i_one >= 0 else math.inf,
                                      firstorder_pred_ratio=fo_ratio))
                    del sc_true
                for regime in REGIMES:
                    selP = Ptn if regime == "oracle" else Pen
                    target = 0.95 * float(selP[idx_single].max())
                    sc = _scores(selP, W, objective, target)
                    args = (noise, regime, objective, selP, Ptn, target if pf else math.nan, pstar_true)
                    i_single = _argbest(sc, selP, idx_single, pf)
                    i_staged = _argbest(sc, selP, None, pf)
                    picks.append(row(offsets[0] + kopt[regime], "single_kopt", -1, *args))
                    picks.append(row(i_single, "single_best", -1, *args))
                    picks.append(row(i_staged, "staged_best", -1, *args))
                    if K >= 2:
                        cache = {}
                        for j in set(choice.values()) | ({jstar} if jstar >= 0 else set()):
                            cache[j] = _argbest(sc, selP, idx_first[j], pf)
                        for meth in RULES:
                            picks.append(row(cache[choice[meth]], meth, choice[meth], *args))
                        picks.append(row(cache[jstar] if jstar >= 0 else -1, "best_singleton_first", jstar, *args))
                        use_rule = fo_ratio < 1.0
                        picks.append(row(cache[ja] if use_rule else i_single, "firstorder_planner",
                                         ja if use_rule else -1, *args))
                        if model == "B" and noise == "clean" and objective in ("ecs", "fixed"):
                            for i in [i_staged] + [cache[choice[mm]] for mm in RULES] + [cache.get(jstar, -1)]:
                                if i >= 0:
                                    p = int(pid[i])
                                    tgt = (p, tuple(int(x) for x in kv[i, :len(plans[p])]))
                                    if tgt not in sel_targets:
                                        sel_targets.append(tgt)
                    del sc
            if p2 > 0:
                del Ptn, Pen
        del cx, oq, dp, nr, W
    res = {"picks": picks, "rules": rules}
    if verify:
        res["verify"] = verify_cell(rec, plans, offsets, Pt, kv, keep, kmax, sel_targets)
    return res


# --------------------------------------------------------------------------
# exact checks for one cell
# --------------------------------------------------------------------------

def verify_cell(rec: dict, plans, offsets, Pt, kv, keep: dict, kmax: int, sel_targets) -> dict:
    N, n, K, M = rec["N"], rec["n"], rec["K"], rec["M"]
    T = rec["T"]
    full = (1 << K) - 1
    key = f"{rec['dataset']}|{rec['query_id']}|{rec['seed']}|{N}"
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    B, A, Cal = keep["B"], keep["A"], keep["B_diffcal"]
    oracB, zrefB = rec["oracles"]["B"], rec["zrefs"]["B"]
    oracA, zrefA = rec["oracles"]["A"], rec["zrefs"]["A"]
    sets_cache: dict = {}

    def sset(mask):
        if mask not in sets_cache:
            sets_cache[mask] = np.flatnonzero(T[S.mask_members(mask)].all(0))
        return sets_cache[mask]

    e_reflect = e_explicit = e_grid = e_cost = e_noise = orth = 0.0
    n_reflect = n_explicit = 0
    ecsB = _scores(Pt, B["W"], "ecs", 0.0)
    for p, plan in enumerate(plans):
        pm = S.prefix_masks(plan)
        m = len(pm)
        sets = [sset(u) for u in pm]
        sizes = [len(x) for x in sets]
        lo, hi = offsets[p], offsets[p + 1]
        loc = _argbest(ecsB[lo:hi], Pt[lo:hi], None, False)
        if loc < 0:
            loc = int(np.argmax(Pt[lo:hi]))
        kvecs = {tuple(int(x) for x in kv[lo + loc, :m]), tuple([1] * m)}
        while len(kvecs) < 4:
            kvecs.add(tuple(int(x) for x in rng.integers(0, kmax + 1, size=m)))
        for ks in sorted(kvecs):
            flat = lo + int(np.ravel_multi_index(ks, (kmax + 1,) * m))
            pf = S.success_formula(N, sizes, ks)
            e_grid = max(e_grid, abs(pf - Pt[flat]))
            pr, _ = S.simulate_reflections(N, sets, ks)
            e_reflect = max(e_reflect, abs(pf - pr))
            n_reflect += 1
            if N <= EXPLICIT_ALL_MAX_N:
                pe, o = S.simulate_explicit(N, sets, ks)
                e_explicit = max(e_explicit, abs(pf - pe))
                orth = max(orth, o)
                n_explicit += 1
            for (orc, zr, arr) in ((oracB, zrefB, B), (oracA, zrefA, A)):
                pc = S.plan_cost(n, [orc[u] for u in pm], zr, ks)
                e_cost = max(e_cost, abs(pc["weighted"] - arr["W"][flat]) / arr["W"][flat],
                              abs(pc["cx"] - arr["cx"][flat]))
            pc = S.plan_cost(n, [oracB[u] for u in pm], zrefB, ks)
            l1 = S.log_survival_per_stage(n, [oracB[u] for u in pm], zrefB, ks, 1e-4)
            l2 = float(S.log_survival_from_totals(pc["cx"], pc["oneq"], n, 1e-4))
            e_noise = max(e_noise, abs(l1 - l2) / max(1.0, abs(l1)))
    # explicit matrices for the selected plans at larger N, plus one random plan
    if N > EXPLICIT_ALL_MAX_N:
        targets = list(sel_targets[:EXPLICIT_TARGETS_MAX])
        q = int(rng.integers(len(plans)))
        targets.append((q, tuple(int(x) for x in rng.integers(1, 4, size=len(plans[q])))))
        for (q, ks) in targets:
            sets_q = [sset(u) for u in S.prefix_masks(plans[q])]
            pf = S.success_formula(N, [len(x) for x in sets_q], ks)
            pe, o = S.simulate_explicit(N, sets_q, ks)
            e_explicit = max(e_explicit, abs(pf - pe))
            orth = max(orth, o)
            n_explicit += 1
    # identities over the whole grid: H layers = 2 R_0 + 1; B_diffcal = B + R_0 count x delta
    diff = rec["diff"]
    delta = diff.weighted - zrefB.weighted - 2 * n
    id_h = float(np.max(np.abs(B["nh"] - 2 * B["nref"] - 1)))
    id_cal = float(np.max(np.abs(Cal["W"] - (B["W"] + B["nref"] * delta)) / B["W"]))
    # m = 1 reconciliation with the SPEC single-stage formula k (C_or + C_diff) + 2n
    c_or, c_cmp = rec["comp_full"], rec["compiled_full"]
    ks = np.arange(kmax + 1)
    sl = slice(offsets[0], offsets[1])
    W1, cx1, Wcal1 = B["W"][sl], B["cx"][sl], Cal["W"][sl]
    spec = ks * (c_or.weighted + diff.weighted) + 2 * n
    spec_compiled = ks * (c_cmp.weighted + diff.weighted) + 2 * n
    k1 = ks >= 1
    return {"dataset": rec["dataset"], "query_id": rec["query_id"], "K": K, "seed": rec["seed"], "N": N, "M": M,
            "n_plans": len(plans), "n_reflect": n_reflect, "n_explicit": n_explicit,
            "max_err_reflect": e_reflect, "max_err_explicit": e_explicit, "max_err_grid": e_grid,
            "max_orth_err": orth, "max_rel_err_cost": e_cost, "max_rel_err_noise_recursion": e_noise,
            "max_abs_h_minus_2r_minus_1": id_h, "max_rel_err_diffcal_identity": id_cal,
            "m1_delta_per_iter": delta, "m1_max_resid_after_delta": float(np.max(np.abs(W1 - spec + ks * delta))),
            "m1_max_rel_diff": float(np.max(np.abs(W1 - spec) / spec)),
            "m1_max_cx_diff": float(np.max(np.abs(cx1 - ks * (c_or.cx + diff.cx)))),
            "m1_diffcal_max_abs_diff": float(np.max(np.abs(Wcal1 - spec))),
            "m1_ratio_vs_compiled_oracle_min": float(np.min(W1[k1] / spec_compiled[k1])) if k1.any() else math.nan,
            "m1_ratio_vs_compiled_oracle_max": float(np.max(W1[k1] / spec_compiled[k1])) if k1.any() else math.nan,
            "A_oracle_check_max": float(max(abs(x) for x in rec["A_oracle_check"])),
            "diff_cx_minus_zref_cx": float(rec["diff_cx_minus_zref_cx"]),
            "compiled_over_compositional_w": c_cmp.weighted / c_or.weighted if K >= 2 else math.nan,
            "compiled_over_compositional_cx": c_cmp.cx / c_or.cx if K >= 2 else math.nan}


# --------------------------------------------------------------------------
# Qiskit check
# --------------------------------------------------------------------------

def qiskit_check(recs: dict, picks: pd.DataFrame, quick: bool, log) -> pd.DataFrame:
    from qiskit_aer import AerSimulator

    sim = AerSimulator(method="statevector")
    Ns = [8] if quick else [8, 16]
    sel = picks[(picks.model == "B") & (picks.noise == "clean") & (picks.regime == "oracle") & (picks.objective == "ecs")
                & (picks.K >= 2) & (picks.seed == 11) & (picks.N.isin(Ns))]
    keys = sorted(set(zip(sel.dataset, sel.query_id, sel.seed, sel.N)), key=lambda x: (x[3], x[0], x[1]))
    if quick:
        keys = keys[:2]
    rows = []
    n_compile = 0
    for key in keys:
        rec = recs[key]
        N, K, T = rec["N"], rec["K"], rec["T"]
        truths = [set(np.flatnonzero(T[j]).tolist()) for j in range(K)]
        plans = S.ordered_partitions(K)
        lab2plan = {S.plan_label(p): p for p in plans}
        cs = sel[(sel.dataset == key[0]) & (sel.query_id == key[1]) & (sel.N == key[3])]
        todo = []
        for meth in ("staged_best", "rule_firstorder"):
            r = cs[cs.method == meth]
            if len(r) and bool(r.iloc[0].feasible):
                todo.append((meth, lab2plan[r.iloc[0].plan], tuple(int(x) for x in str(r.iloc[0].ks).split(","))))
        rng = np.random.default_rng(zlib.crc32(("q" + "|".join(map(str, key))).encode()))
        multi = [p for p in plans if len(p) == min(K, 3)]
        rp = multi[int(rng.integers(len(multi)))]
        todo.append(("random_plan", rp, tuple(int(x) for x in rng.integers(1, 3, size=len(rp)))))
        for meth, plan, ks in todo:
            pm = S.prefix_masks(plan)
            sets = [np.flatnonzero(T[S.mask_members(u)].all(0)) for u in pm]
            pf = S.success_formula(N, [len(x) for x in sets], ks)
            t0 = time.time()
            qc = S.staged_circuit(N, truths, plan, ks)
            q2 = qc.copy()
            q2.save_statevector()
            sv = np.asarray(sim.run(q2).result().get_statevector(q2))
            probs = (np.abs(sv) ** 2).reshape(2 ** K, N)    # basis index = index + N * flags
            p_q = float(probs[0, sets[-1]].sum())
            leak = float(probs[1:, :].sum())
            pr, _ = S.simulate_reflections(N, sets, ks)
            pe, _ = S.simulate_explicit(N, sets, ks)
            row = {"dataset": key[0], "query_id": key[1], "K": K, "seed": key[2], "N": N, "M": rec["M"],
                   "method": meth, "plan": S.plan_label(plan), "ks": ",".join(map(str, ks)),
                   "P_formula": pf, "P_qiskit": p_q, "P_reflect": pr, "P_explicit": pe,
                   "abs_err_qiskit": abs(p_q - pf), "flag_leak": leak, "gates": int(qc.size()),
                   "sim_s": time.time() - t0}
            comp = S.plan_cost(rec["n"], [rec["oracles"]["B"][u] for u in pm], rec["zrefs"]["B"], ks)
            row["compositional_cx"] = comp["cx"]
            row["compositional_C"] = comp["weighted"]
            if (not quick) and meth == "staged_best" and N == 8 and n_compile < 4:
                from src.circuits import count_ops
                c = count_ops(qc)
                row["compiled_cx"] = c["cx"]
                row["compiled_C"] = c["oneq"] + S.ALPHA * c["cx"] + rec["n"]   # + n measurements
                n_compile += 1
            rows.append(row)
        log(f"  qiskit {key[0]} {key[1]} N={N}: {len(todo)} circuits")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# cluster bootstrap
# --------------------------------------------------------------------------

class Boot:
    """Cluster bootstrap over (dataset, query): B resamples of the clusters, with replacement."""

    def __init__(self, B: int, seed: int = BOOT_SEED):
        self.B, self.seed, self._w = B, seed, {}

    def weights(self, clusters: tuple) -> np.ndarray:
        if clusters not in self._w:
            rng = np.random.default_rng(self.seed)
            C = len(clusters)
            draws = rng.integers(0, C, size=(self.B, C))
            self._w[clusters] = np.stack([np.bincount(r, minlength=C) for r in draws]).astype(float)
        return self._w[clusters]

    def stats(self, values, cluster_ids) -> dict:
        v = np.asarray(values, dtype=float)
        cid = np.asarray(cluster_ids)
        ok = np.isfinite(v)
        v, cid = v[ok], cid[ok]
        if len(v) == 0:
            return {"n_cells": 0}
        clusters = tuple(sorted(set(cid.tolist())))
        pos = {c: i for i, c in enumerate(clusters)}
        ci = np.array([pos[c] for c in cid])
        W = self.weights(clusters)
        C = len(clusters)
        sums = np.bincount(ci, v, C)
        cnts = np.bincount(ci, None, C)
        with np.errstate(invalid="ignore", divide="ignore"):
            bmean = (W @ sums) / (W @ cnts)
        order = np.argsort(v, kind="stable")
        vs, cs = v[order], ci[order]
        cum = np.cumsum(W[:, cs], axis=1)
        tot = cum[:, -1]
        lo = (tot + 1) // 2
        hi = tot // 2 + 1
        ilo = np.minimum((cum < lo[:, None]).sum(1), len(vs) - 1)
        ihi = np.minimum((cum < hi[:, None]).sum(1), len(vs) - 1)
        bmed = np.where(tot > 0, 0.5 * (vs[ilo] + vs[ihi]), np.nan)
        return {"n_cells": int(len(v)), "n_clusters": int(C),
                "mean": float(v.mean()), "mean_ci": [float(x) for x in np.nanpercentile(bmean, [2.5, 97.5])],
                "median": float(np.median(v)), "median_ci": [float(x) for x in np.nanpercentile(bmed, [2.5, 97.5])]}


# --------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------

def ratio_table(picks: pd.DataFrame) -> pd.DataFrame:
    """One row per cell x configuration with per-method metrics and ratios to single_best."""
    keys = ["dataset", "query_id", "K", "seed", "N", "n", "M", "model", "noise", "regime", "objective"]
    vals = ["ECS", "ECS_cx", "C", "cx", "depth", "P_true", "feasible", "m", "m_eff", "first_single", "j", "ks"]
    wide = picks.pivot_table(index=keys, columns="method", values=vals, aggfunc="first")
    wide.columns = [f"{a}__{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    per_run = (wide.objective == "fixed").to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        for meth in METHODS:
            if f"ECS__{meth}" not in wide:
                continue
            num = np.where(per_run, wide[f"C__{meth}"], wide[f"ECS__{meth}"]).astype(float)
            den = np.where(per_run, wide["C__single_best"], wide["ECS__single_best"]).astype(float)
            wide[f"ratio__{meth}"] = num / den
            num = np.where(per_run, wide[f"cx__{meth}"], wide[f"ECS_cx__{meth}"]).astype(float)
            den = np.where(per_run, wide["cx__single_best"], wide["ECS_cx__single_best"]).astype(float)
            wide[f"ratiocx__{meth}"] = num / den
            # repeat-until-success cost actually realised, whatever the objective
            wide[f"ecsratio__{meth}"] = wide[f"ECS__{meth}"].astype(float) / wide["ECS__single_best"].astype(float)
    wide["cluster"] = wide.dataset + "|" + wide.query_id
    wide["stratum"] = np.where(wide.M / wide.N < 0.25, "M/N<1/4", "M/N>=1/4")
    return wide


def group_stats(boot: Boot, df: pd.DataFrame, col: str) -> dict:
    """Reduction 1 - ratio: mean and median with cluster-bootstrap CIs, shares helped / hurt."""
    r = df[col].astype(float)
    st = boot.stats(1.0 - r, df["cluster"])
    if st.get("n_cells", 0) == 0:
        return st
    rr = r[np.isfinite(r)]
    st["share_helps_1pct"] = float((rr < 0.99).mean())
    st["share_worse_1pct"] = float((rr > 1.01).mean())
    st["geomean_ratio"] = float(np.exp(np.log(rr[rr > 0]).mean())) if (rr > 0).any() else None
    return st


def summarise(wide: pd.DataFrame, rules: pd.DataFrame, verify: pd.DataFrame, qk: pd.DataFrame,
              boot: Boot, recs: dict, quick: bool) -> dict:
    out: dict = {"definitions": {
        "reduction": "1 - (method / best single-stage plan, same cell, regime, cost model, noise and objective). "
                     "Objectives 'ecs' and 'ecs_free': ratio of the expected cost to the first verified hit, C / P_true; "
                     "objective 'fixed': ratio of the per-run cost C.  '_cx' versions use CX counts (CX / P_true, CX per run).",
        "objectives": {"ecs": "minimum C/P subject to P >= 0.5 (SPEC Fuse rule)",
                       "ecs_free": "minimum C/P with no success floor (k = 0 sampling allowed)",
                       "fixed": "minimum C subject to P >= 0.95 x the best single-stage success (same regime)"},
        "regimes": {"oracle": "true |S_i| for every prefix",
                    "realistic": "|S_i| = t_j for a one-predicate prefix, N prod s_j (rounded, clipped to [1, N], "
                                 "[1, N-1] for the full conjunction) otherwise; plans chosen with these estimates, "
                                 "evaluated with the true sets"},
        "ci": "95% percentile intervals, cluster bootstrap over (dataset, query), B resamples, numpy default_rng(20261208); "
              "K = 2, 4 and 5 each have 2 clusters (the same hand-written query on both datasets), K = 3 has 4, "
              "so per-K intervals are descriptive only",
        "cells": "K >= 2 cells only (K = 1 has a single plan); 'helps' = ratio < 0.99, 'worse' = ratio > 1.01; "
                 "cells whose best single-stage plan is infeasible under the objective are excluded and counted",
        "cost": "C = n1q + 10 CX, compositional: C(A_0) = n, C(A_i) = (2k_i+1) C(A_{i-1}) + k_i (C(O_i) + C(R_0)), "
                "total = C(A_m) + n; depth is the serial sum of block depths",
        "methods": {
            "single_kopt": "one stage, k = round(pi/(4 theta) - 1/2) at M (oracle) or M_hat (realistic)",
            "single_best": "one stage, k optimal for the objective (objective 'ecs' = SPEC Fuse rule)",
            "staged_best": "best of all ordered partitions with m <= 3 stages and k_i in 0..k_max",
            "rule_firstorder": "(a) first stage {j}, j = argmin (pi/2)(C(O_j)+C(R_0)) + sqrt(s_j)(C(O_full)+C(R_0)); "
                               "rest of the plan and all k optimised, k_1 >= 1",
            "rule_rarity": "(b) first stage = predicate with the smallest prevalence s_j",
            "rule_cost": "(c) first stage = predicate with the cheapest single-predicate oracle C(O_j)",
            "rule_care": "(d) first stage = first predicate of the first-submission CARE order, max -ln(s_j)/G_j",
            "best_singleton_first": "first stage = the best single predicate j* (oracle information)",
            "firstorder_planner": "rule (a) when its predicted staged/single ratio is < 1, otherwise single_best"},
        "noise": {k: {"p2": v[0], "p1": v[0] / 10, "readout": v[1]} for k, v in NOISE.items()},
        "noise_model": "global depolarising once per application of each Q_i, lambda_i from the compositional gate "
                       "counts of that application (nested A_{i-1} and A_{i-1}^dagger included); equivalent to "
                       "(1-p2)^CX (1-p1)^n1q over every gate after the first Hadamard layer",
        "models": {"B": "compiled bitmap blocks, compositional (cell_costs.csv B_*); one-predicate prefix = B_phase",
                   "A": "attribute comparators, compositional: 2 x A_cmp per predicate + flag mark (idle 8); R_0 = B_zref",
                   "B_diffcal": "model B with C(R_0) one-qubit count = B_diff_oneq - 2n, so H R_0 H costs B_diff exactly",
                   "B_compiled": "model B with every multi-predicate prefix oracle scaled by the cell's ratio "
                                 "compiled B_oracle / compositional full oracle (per CX, n1q, depth)"}}}
    # ---------------- verification ----------------
    v = verify
    out["verification"] = {
        "cells": int(len(v)), "plans_checked": int(v.n_plans.sum()),
        "reflection_sims": int(v.n_reflect.sum()), "explicit_matrix_sims": int(v.n_explicit.sum()),
        "max_abs_err_formula_vs_reflection": float(v.max_err_reflect.max()),
        "max_abs_err_formula_vs_explicit": float(v.max_err_explicit.max()),
        "max_abs_err_formula_vs_vectorised_grid": float(v.max_err_grid.max()),
        "max_orthogonality_err_explicit": float(v.max_orth_err.max()),
        "max_rel_err_cost_recursion": float(v.max_rel_err_cost.max()),
        "max_rel_err_noise_per_stage_vs_totals": float(v.max_rel_err_noise_recursion.max()),
        "max_abs_h_layers_minus_2r_minus_1": float(v.max_abs_h_minus_2r_minus_1.max()),
        "max_rel_err_diffcal_identity": float(v.max_rel_err_diffcal_identity.max()),
        "A_oracle_equals_compositional_max_abs_diff": float(v.A_oracle_check_max.max()),
        "max_abs_diff_cx_minus_zref_cx": float(v.diff_cx_minus_zref_cx.abs().max()),
    }
    if len(qk):
        q = {"circuits": int(len(qk)), "cells": int(len(set(zip(qk.dataset, qk.query_id, qk.N)))),
             "N_values": sorted(int(x) for x in qk.N.unique()),
             "queries": sorted(set(qk.dataset + "|" + qk.query_id)),
             "max_abs_err_formula_vs_qiskit": float(qk.abs_err_qiskit.max()),
             "max_flag_leak": float(qk.flag_leak.max()),
             "max_abs_err_qiskit_vs_explicit": float((qk.P_qiskit - qk.P_explicit).abs().max()),
             "gates_max": int(qk.gates.max())}
        if "compiled_cx" in qk:
            cc = qk.dropna(subset=["compiled_cx"])
            if len(cc):
                q["compiled_vs_compositional_cx_ratio"] = [float(x) for x in (cc.compiled_cx / cc.compositional_cx)]
                q["compiled_vs_compositional_C_ratio"] = [float(x) for x in (cc.compiled_C / cc.compositional_C)]
        out["verification"]["qiskit"] = q
    # ---------------- m = 1 reconciliation ----------------
    dl = v.groupby(v.N.map(lambda x: int(round(math.log2(x)))))["m1_delta_per_iter"].agg(["min", "max"])
    out["m1_reconciliation"] = {
        "statement": "For m = 1 the staged recursion gives k (C_or + C(R_0) + 2n) + 2n and the SPEC gives "
                     "k (C_or + C_diff) + 2n.  CX counts agree exactly (B_diff_cx = B_zref_cx); the two differ by "
                     "k * delta, delta = C_diff - C(R_0) - 2n, a one-qubit-gate difference from compiling H R_0 H as "
                     "one block.  Every R_0 in a staged circuit sits between two Hadamard layers (layers = 2 R_0 + 1), "
                     "so for every plan the conventions differ by (number of R_0) * delta; variant B_diffcal sets "
                     "C(R_0) := C_diff - 2n and reproduces the SPEC single-stage cost exactly.  All plans, single-stage "
                     "included, are costed with the same recursion and the same compositional oracle.",
        "delta_by_n": {int(k): [float(a), float(b)] for k, (a, b) in dl.iterrows()},
        "max_residual_after_k_delta": float(v.m1_max_resid_after_delta.max()),
        "max_relative_difference": float(v.m1_max_rel_diff.max()),
        "max_cx_difference": float(v.m1_max_cx_diff.max()),
        "B_diffcal_max_abs_difference": float(v.m1_diffcal_max_abs_diff.max()),
        "vs_compiled_single_circuit_oracle": {
            "statement": "with C_or = compiled B_oracle (one circuit) instead of the compositional sum, m = 1 costs "
                         "differ by this ratio (k >= 1); the separately compiled blocks use an idle flag qubit known "
                         "to be |0> as a clean ancilla, the single compiled circuit cannot after the first block",
            "ratio_min": float(v.m1_ratio_vs_compiled_oracle_min.min()),
            "ratio_max": float(v.m1_ratio_vs_compiled_oracle_max.max())}}
    rho = v.dropna(subset=["compiled_over_compositional_w"])
    out["compiled_vs_compositional_full_oracle"] = {
        "statement": "compiled single circuit B_oracle / compositional sum of separately compiled blocks, K >= 2 cells",
        "weighted_median": float(rho.compiled_over_compositional_w.median()),
        "weighted_min": float(rho.compiled_over_compositional_w.min()),
        "weighted_max": float(rho.compiled_over_compositional_w.max()),
        "cx_median": float(rho.compiled_over_compositional_cx.median()),
        "weighted_median_by_N": {int(k): float(x) for k, x in rho.groupby("N").compiled_over_compositional_w.median().items()}}
    # ---------------- comparisons ----------------
    comp = {}
    multi = wide[wide.K >= 2]
    primary = {("B", "clean"), ("A", "clean")}
    for (model, noise, regime, objective), g in multi.groupby(["model", "noise", "regime", "objective"]):
        key = f"{model}|{noise}|{regime}|{objective}"
        res = {"cells_K>=2": int(len(g))}
        feas_single = g["feasible__single_best"].astype(bool)
        feas_staged = g["feasible__staged_best"].astype(bool)
        res["infeasible_single"] = int((~feas_single).sum())
        res["infeasible_staged"] = int((~feas_staged).sum())
        res["staged_feasible_single_not"] = int((feas_staged & ~feas_single).sum())
        gg = g[feas_single]
        methods = {}
        for meth in METHODS:
            if meth == "single_best" or f"ratio__{meth}" not in gg:
                continue
            mres = {"all": group_stats(boot, gg, f"ratio__{meth}"),
                    "cx_all": group_stats(boot, gg, f"ratiocx__{meth}")}
            if objective == "fixed":
                mres["ecs_all"] = group_stats(boot, gg, f"ecsratio__{meth}")
                mres["mean_P_true"] = float(np.nanmean(gg[f"P_true__{meth}"].astype(float)))
            mres["by_K"] = {int(k): group_stats(boot, s, f"ratio__{meth}") for k, s in gg.groupby("K")}
            full_breakdown = (model, noise) in primary and meth in ("staged_best", "rule_firstorder", "firstorder_planner")
            if full_breakdown:
                mres["cx_by_K"] = {int(k): group_stats(boot, s, f"ratiocx__{meth}") for k, s in gg.groupby("K")}
                mres["by_N"] = {int(k): group_stats(boot, s, f"ratio__{meth}") for k, s in gg.groupby("N")}
                mres["cx_by_N"] = {int(k): group_stats(boot, s, f"ratiocx__{meth}") for k, s in gg.groupby("N")}
                mres["by_stratum"] = {k: group_stats(boot, s, f"ratio__{meth}") for k, s in gg.groupby("stratum")}
            methods[meth] = mres
        res["methods"] = methods
        if objective == "fixed":
            res["mean_P_true_single_best"] = float(gg["P_true__single_best"].astype(float).mean())
        st = g[feas_staged]
        res["best_plan_stages"] = {int(k): int(x) for k, x in st["m__staged_best"].astype(int).value_counts().sort_index().items()}
        res["best_plan_amplified_stages"] = {int(k): int(x) for k, x in
                                             st["m_eff__staged_best"].astype(int).value_counts().sort_index().items()}
        res["best_plan_first_stage_single_predicate_share"] = float(st["first_single__staged_best"].astype(bool).mean()) if len(st) else None
        res["best_plan_any_k_at_kmax"] = int(sum(
            1 for _, r in st.iterrows()
            if max(int(x) for x in str(r["ks__staged_best"]).split(",")) == S.kmax_for(int(r.N))))
        comp[key] = res
    out["comparisons"] = comp
    # plans whose realised success is near zero make C/P unbounded, so means of ECS ratios are not
    # informative there; count those cells per method (medians and shares are robust to them)
    low = {}
    for (model, noise, regime, objective), g in multi.groupby(["model", "noise", "regime", "objective"]):
        e = {"cells": int(len(g))}
        for meth in METHODS:
            col = f"P_true__{meth}"
            if col not in g:
                continue
            p = g[col].astype(float)
            e[meth] = {"P_true_below_0.05": int((p < 0.05).sum()), "P_true_below_0.25": int((p < 0.25).sum()),
                       "infeasible": int(p.isna().sum())}
        low[f"{model}|{noise}|{regime}|{objective}"] = e
    out["low_success_counts"] = {
        "statement": "K >= 2 cells whose selected plan has true success below 0.05 or 0.25 (plans chosen with "
                     "estimated counts can have near-zero true success; their ECS is then unbounded and dominates "
                     "means of ECS ratios, so medians are the quantities to quote in the realistic regime)",
        **low}
    # realistic-regime plans against the oracle single-stage optimum (estimation error and staging gain together)
    cross = {}
    for model in ("B", "A"):
        for objective in ("ecs", "ecs_free"):
            a = multi[(multi.model == model) & (multi.noise == "clean") & (multi.objective == objective)]
            o = a[a.regime == "oracle"].set_index(["dataset", "query_id", "seed", "N"])
            r = a[a.regime == "realistic"].set_index(["dataset", "query_id", "seed", "N"])
            j = r.join(o[["ECS__single_best"]].rename(columns={"ECS__single_best": "ECS_oracle_single"}), how="inner")
            j = j[np.isfinite(j.ECS_oracle_single.astype(float))].reset_index()
            res = {}
            for meth in ("single_best", "single_kopt", "staged_best", "firstorder_planner"):
                j[f"x__{meth}"] = j[f"ECS__{meth}"].astype(float) / j.ECS_oracle_single.astype(float)
                res[meth] = group_stats(boot, j, f"x__{meth}")
            cross[f"{model}|clean|{objective}"] = res
    out["realistic_vs_oracle_single_best"] = {
        "statement": "ECS of plans chosen with estimated counts (realistic regime) relative to the oracle-information "
                     "best single-stage plan of the same cell; reduction = 1 - ratio", **cross}
    # ---------------- rules ----------------
    racc = {}
    for (model, noise, objective), g in rules[rules.K >= 2].groupby(["model", "noise", "objective"]):
        key = f"{model}|{noise}|{objective}"
        g = g[g.j_star >= 0].copy()
        g["cluster"] = g.dataset + "|" + g.query_id
        vals = g.vals.map(lambda x: [float(y) for y in x.split("|")])
        best_any = g.best_any.astype(float).to_numpy()
        rr = {"cells": int(len(g))}
        for meth in RULES:
            col = RULE_COL[meth]
            hit = (g[col] == g.j_star).astype(float)
            near = np.array([vl[j] <= (1 + 0.01) * vl[js] for vl, j, js in zip(vals, g[col], g.j_star)], dtype=float)
            near_any = np.array([vl[j] <= (1 + 0.01) * b for vl, j, b in zip(vals, g[col], best_any)], dtype=float)
            rr[meth] = {"picks_optimum": boot.stats(hit, g.cluster),
                        "within_1pct_of_best_singleton_first": boot.stats(near, g.cluster),
                        "within_1pct_of_best_plan": boot.stats(near_any, g.cluster),
                        "picks_optimum_by_K": {int(k): float(s.mean()) for k, s in hit.groupby(g.K)}}
        rr["best_plan_starts_with_single_predicate_share"] = float(
            np.mean([min(vl) <= (1 + TIE_REL) * b for vl, b in zip(vals, best_any)]))
        rr["rules_agree_all_four"] = float(((g.j_firstorder == g.j_rarity) & (g.j_rarity == g.j_cost)
                                            & (g.j_cost == g.j_care)).mean())
        rr["firstorder_equals_rarity"] = float((g.j_firstorder == g.j_rarity).mean())
        rr["firstorder_equals_cost"] = float((g.j_firstorder == g.j_cost).mean())
        racc[key] = rr
    out["rule_accuracy"] = racc
    # ---------------- when staging does not help ----------------
    nohelp = {}
    for model in ("B", "A"):
        for objective in ("ecs", "ecs_free", "fixed"):
            g = multi[(multi.model == model) & (multi.noise == "clean") & (multi.regime == "oracle")
                      & (multi.objective == objective) & multi["feasible__single_best"].astype(bool)].copy()
            r = g["ratio__staged_best"].astype(float)
            g["helps"] = r < 0.99
            kk = list(zip(g.dataset, g.query_id, g.seed.astype(int), g.N.astype(int)))
            g["s_min"] = [min(recs[k]["s"]) for k in kk]
            g["cost_ratio_min"] = [recs[k][f"cost_ratio_min_{model}"] for k in kk]
            g["MN"] = g.M / g.N
            rl = rules[(rules.model == model) & (rules.noise == "clean") & (rules.objective == objective) & (rules.K >= 2)]
            g = g.merge(rl[["dataset", "query_id", "seed", "N", "firstorder_pred_ratio"]],
                        on=["dataset", "query_id", "seed", "N"])
            pred = g.firstorder_pred_ratio < 1.0
            sbin = pd.cut(g.s_min, [0, 0.1, 0.2, 0.35, 1.0], include_lowest=True).astype(str)
            cbin = pd.cut(g.cost_ratio_min, [0, 0.05, 0.1, 0.2, 1.0], include_lowest=True).astype(str)

            def share(col):
                return {str(k): {"cells": int(len(s)), "share_no_gain": float((~s.helps).mean())}
                        for k, s in g.groupby(col)}

            nohelp[f"{model}|{objective}"] = {
                "cells": int(len(g)), "share_no_gain": float((~g.helps).mean()),
                "by_K": share("K"), "by_N": share("N"), "by_stratum": share("stratum"),
                "by_smallest_prevalence": {str(k): {"cells": int(len(s)), "share_no_gain": float((~s.helps).mean())}
                                           for k, s in g.groupby(sbin)},
                "by_cheapest_single_oracle_over_full": {str(k): {"cells": int(len(s)), "share_no_gain": float((~s.helps).mean())}
                                                        for k, s in g.groupby(cbin)},
                "median_s_min_helped": float(g[g.helps].s_min.median()) if g.helps.any() else None,
                "median_s_min_not_helped": float(g[~g.helps].s_min.median()) if (~g.helps).any() else None,
                "median_MN_helped": float(g[g.helps].MN.median()) if g.helps.any() else None,
                "median_MN_not_helped": float(g[~g.helps].MN.median()) if (~g.helps).any() else None,
                "firstorder_stage_decision_accuracy": float((pred == g.helps).mean()),
                "firstorder_predicts_gain_share": float(pred.mean()),
                "actual_gain_share": float(g.helps.mean())}
    out["when_staging_does_not_help"] = nohelp
    # ---------------- uniform sampling reference ----------------
    samp = {}
    for model in ("B", "A"):
        g = wide[(wide.model == model) & (wide.noise == "clean") & (wide.regime == "oracle") & (wide.objective == "ecs")]
        ecs_s = 2 * g.n * g.N / g.M
        samp[model] = {
            "share_cells_sampling_cheaper_than_single_best": float((ecs_s < g["ECS__single_best"].astype(float)).mean()),
            "share_cells_sampling_cheaper_than_staged_best": float((ecs_s < g["ECS__staged_best"].astype(float)).mean()),
            "median_single_best_over_sampling": float((g["ECS__single_best"].astype(float) / ecs_s).median())}
    out["uniform_sampling_reference"] = {
        "statement": "k = 0 in every stage (prepare H^n, measure, check classically): ECS = 2n N / M, all cells; "
                     "objective 'ecs' excludes it whenever M/N < 1/2, objective 'ecs_free' allows it",
        **samp}
    out["quick"] = bool(quick)
    return out


def headline(summary: dict) -> dict:
    """The numbers most likely to be quoted, copied from the full summary."""
    c = summary["comparisons"]
    h = {"verification": {k: summary["verification"].get(k) for k in (
        "cells", "plans_checked", "reflection_sims", "explicit_matrix_sims", "max_abs_err_formula_vs_reflection",
        "max_abs_err_formula_vs_explicit")}}
    if "qiskit" in summary["verification"]:
        q = summary["verification"]["qiskit"]
        h["verification"].update({"qiskit_circuits": q["circuits"], "max_abs_err_formula_vs_qiskit": q["max_abs_err_formula_vs_qiskit"],
                                  "max_flag_leak": q["max_flag_leak"]})

    def pick(key, meth, field="all"):
        m = c.get(key, {}).get("methods", {}).get(meth, {})
        st = m.get(field, {})
        return {k: st.get(k) for k in ("n_cells", "mean", "mean_ci", "median", "median_ci", "share_helps_1pct",
                                        "share_worse_1pct")} if st else None

    for key in [f"{mo}|{nz}|{rg}|{ob}" for mo in ("B", "A") for nz in ("clean", "p2=1e-5", "p2=1e-4")
                for rg in ("oracle", "realistic") for ob in ("ecs", "ecs_free", "fixed")]:
        if key not in c:
            continue
        e = {"infeasible_single": c[key]["infeasible_single"],
             "staged_feasible_single_not": c[key]["staged_feasible_single_not"]}
        for meth in ("staged_best", "firstorder_planner", *RULES):
            e[meth] = {"reduction": pick(key, meth), "cx_reduction": pick(key, meth, "cx_all")}
        h[key] = e
    for key in ("B_diffcal|clean|oracle|ecs", "B_compiled|clean|oracle|ecs", "B_diffcal|clean|realistic|ecs",
                "B_compiled|clean|realistic|ecs"):
        if key in c:
            h[key] = {"staged_best": {"reduction": pick(key, "staged_best"), "cx_reduction": pick(key, "staged_best", "cx_all")}}
    h["low_success_counts_B_clean"] = {k: v for k, v in summary["low_success_counts"].items()
                                       if k.startswith("B|clean|") and not k.endswith("ecs_free")}
    h["uniform_sampling_reference"] = summary["uniform_sampling_reference"]
    h["note"] = ("objective 'ecs_free' allows k = 0 (uniform sampling), which is cheapest in most cells, so its "
                 "staged reductions are 0 by construction and rule plans (k_1 >= 1 forced) are far worse; "
                 "rules force k_1 >= 1 under every objective, firstorder_planner may decline to stage")
    ra = summary["rule_accuracy"]
    h["rule_picks_optimum_share"] = {k: {m: ra[k][m]["picks_optimum"].get("mean") for m in RULES} for k in ra}
    return h


# --------------------------------------------------------------------------
# figure
# --------------------------------------------------------------------------

FIG_METHODS = [("staged_best", "best staged plan", "o"), ("rule_firstorder", "(a) first-order rule", "s"),
               ("rule_rarity", "(b) rarity only", "^"), ("rule_cost", "(c) cost only", "D"),
               ("rule_care", "(d) CARE score", "v")]
# Okabe-Ito colours (blue, vermillion, bluish green, orange, reddish purple), checked with the
# palette validator: CVD worst all-pairs dE 7.6, so every series also has its own marker shape.
FIG_COLORS = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7"]


def make_figure(wide: pd.DataFrame, out: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#555555", "#e4e4e4"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#b0b0b0", "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink2, "font.family": "sans-serif",
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    panels = [("B", "oracle"), ("B", "realistic"), ("A", "oracle"), ("A", "realistic")]
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.0), sharex=True, sharey=True)
    data = {}
    Ks = sorted(int(k) for k in wide[wide.K >= 2].K.unique())
    ymax = 1.0
    for ax, (model, regime) in zip(axes.ravel(), panels):
        g = wide[(wide.model == model) & (wide.noise == "clean") & (wide.regime == regime)
                 & (wide.objective == "ecs") & (wide.K >= 2) & wide["feasible__single_best"].astype(bool)]
        for i, (meth, lab, mk) in enumerate(FIG_METHODS):
            xs, med, q1, q3, ncell = [], [], [], [], []
            for k in Ks:
                r = g[g.K == k][f"ratio__{meth}"].astype(float)
                r = r[np.isfinite(r)]
                xs.append(Ks.index(k) + (i - 2) * 0.15)
                med.append(float(np.median(r)) if len(r) else math.nan)
                q1.append(float(np.percentile(r, 25)) if len(r) else math.nan)
                q3.append(float(np.percentile(r, 75)) if len(r) else math.nan)
                ncell.append(int(len(r)))
            data[f"{model}|{regime}|{meth}"] = {"K": Ks, "median": med, "q25": q1, "q75": q3, "cells": ncell}
            ymax = max(ymax, np.nanmax(q3))
            ax.vlines(xs, q1, q3, color=FIG_COLORS[i], lw=1.6)
            ax.plot(xs, med, mk, color=FIG_COLORS[i], ms=6, mec=ink, mew=0.6, label=lab, ls="none")
        ax.axhline(1.0, color="#7a7a7a", lw=0.8, ls="--", zorder=0)
        ax.grid(axis="y", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(f"Model {model}, {'true counts' if regime == 'oracle' else 'estimated counts'}",
                     fontsize=8.5, color=ink, loc="left")
        ax.set_xticks(range(len(Ks)))
        ax.set_xticklabels([str(k) for k in Ks])
    axes[0, 0].set_ylim(0, min(ymax * 1.05, 3.0))
    for ax in axes[1]:
        ax.set_xlabel("Number of predicates K")
    for ax in axes[:, 0]:
        ax.set_ylabel("ECS relative to best single-stage plan")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, fontsize=7.5, handletextpad=0.3,
               columnspacing=1.2, labelcolor=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "staged_fig_ecs_by_K.png", dpi=300)
    fig.savefig(out / "staged_fig_ecs_by_K.pdf")
    plt.close(fig)
    return {"description": "median (marker) and interquartile range (bar) over cells of ECS / ECS of the best "
                           "single-stage plan, clean, objective 'ecs'; values below 1 mean the plan is cheaper; "
                           "files staged_fig_ecs_by_K.png (300 dpi) and .pdf",
            "values": data}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="seed 11, N in {8, 16, 32}, B = 2000, small Qiskit check")
    ap.add_argument("--out-dir", default=str(ROOT / "analysis" / "results"))
    ap.add_argument("--workers", type=int, default=1, help="worker processes (at most 2 on the shared machine)")
    ap.add_argument("--boot", type=int, default=None, help="bootstrap resamples (default 10000; 2000 with --quick)")
    ap.add_argument("--skip-qiskit", action="store_true")
    ap.add_argument("--n-values", default=None, help="comma-separated N values to keep (development only)")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    B = args.boot or (2000 if args.quick else 10000)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    if not COST_TABLE.exists():
        raise SystemExit(f"missing {COST_TABLE}; run analysis/cell_costs.py first")
    costs = pd.read_csv(COST_TABLE)
    costs_idx = {(r.dataset, r.query_id, int(r.seed), int(r.N)): r for r in costs.itertuples(index=False)}
    from src.cells import iter_cells

    keepN = {int(x) for x in args.n_values.split(",")} if args.n_values else None
    cells = [c for c in iter_cells()
             if ((not args.quick) or (c["seed"] == 11 and c["N"] in (8, 16, 32))) and (keepN is None or c["N"] in keepN)]
    log(f"{len(cells)} cells; cost table rows {len(costs)}")
    sub = costs[costs.set_index(["dataset", "query_id", "seed", "N"]).index.isin(
        [(c["dataset"], c["query_id"], c["seed"], c["N"]) for c in cells])]
    mb, ma = mark_tables(sub)
    log(f"compiled {len(mb)} model-B and {len(ma)} model-A flag-marking gates")
    recs = {}
    for c in cells:
        key = (c["dataset"], c["query_id"], int(c["seed"]), int(c["N"]))
        row = pd.Series(costs_idx[key]._asdict())
        recs[key] = make_record(c, row, mb, ma)
    del cells
    log("records built and checked against cell_costs.csv")
    keys = sorted(recs, key=lambda k: (-recs[k]["N"] * recs[k]["K"], k))
    picks, rules, verify = [], [], []
    workers = max(1, min(args.workers, 2))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            it = ex.map(process_cell, [recs[k] for k in keys], chunksize=2)
            for i, res in enumerate(it, 1):
                picks += res["picks"]
                rules += res["rules"]
                verify.append(res["verify"])
                if i % 20 == 0:
                    log(f"  {i}/{len(keys)} cells")
    else:
        for i, k in enumerate(keys, 1):
            res = process_cell(recs[k])
            picks += res["picks"]
            rules += res["rules"]
            verify.append(res["verify"])
            if i % 20 == 0:
                log(f"  {i}/{len(keys)} cells")
    picks = pd.DataFrame(picks)
    rules = pd.DataFrame(rules)
    verify = pd.DataFrame(verify)
    log(f"planner done: {len(picks)} picks; max |formula - reflection| {verify.max_err_reflect.max():.2e}, "
        f"max |formula - explicit| {verify.max_err_explicit.max():.2e}")
    qk = pd.DataFrame()
    if not args.skip_qiskit:
        qk = qiskit_check(recs, picks, args.quick, log)
        qk.to_csv(out / "staged_qiskit_check.csv", index=False)
        log(f"qiskit check: {len(qk)} circuits, max |P_qiskit - P_formula| = {qk.abs_err_qiskit.max():.2e}")
    wide = ratio_table(picks)
    boot = Boot(B)
    summary = summarise(wide, rules, verify, qk, boot, recs, args.quick)
    summary["figure"] = make_figure(wide, out)
    summary["inputs"] = {"cell_costs": str(COST_TABLE.relative_to(ROOT)), "cells": len(recs),
                         "cells_K>=2": int(sum(1 for r in recs.values() if r["K"] >= 2)),
                         "clusters_K>=2": int(len({(r["dataset"], r["query_id"]) for r in recs.values() if r["K"] >= 2})),
                         "clusters_by_K": {int(K): int(len({(r["dataset"], r["query_id"]) for r in recs.values() if r["K"] == K}))
                                           for K in sorted({r["K"] for r in recs.values()})},
                         "bootstrap_B": B, "plans_by_K": {K: len(S.ordered_partitions(K)) for K in range(1, 6)},
                         "kmax_by_N": {N: S.kmax_for(N) for N in (8, 16, 32, 64, 128, 256)},
                         "N_values": sorted({r["N"] for r in recs.values()})}
    summary["headline"] = headline(summary)
    summary["runtime_s"] = time.time() - t0
    # ---------------- write ----------------
    prim = wide[(wide.model == "B") & (wide.noise == "clean")]
    keep = ["dataset", "query_id", "K", "seed", "N", "n", "M", "regime", "objective"]
    pcols = picks[(picks.model == "B") & (picks.noise == "clean")].pivot_table(
        index=["dataset", "query_id", "K", "seed", "N", "regime", "objective"], columns="method",
        values=["plan", "ks"], aggfunc="first")
    pcols.columns = [f"{a}__{b}" for a, b in pcols.columns]
    cols = keep + [c for c in prim.columns if c.split("__")[0] in ("ECS", "C", "cx", "depth", "P_true", "ratio", "ratiocx")]
    prim[cols].merge(pcols.reset_index(), on=["dataset", "query_id", "K", "seed", "N", "regime", "objective"]) \
        .to_csv(out / "staged_cells.csv", index=False, float_format="%.6g")
    picks.to_csv(out / "staged_cells_all.csv.gz", index=False, float_format="%.6g", compression="gzip")
    rules.to_csv(out / "staged_rules.csv", index=False, float_format="%.6g")
    verify.to_csv(out / "staged_verification.csv", index=False, float_format="%.6g")
    (out / "staged_summary.json").write_text(json.dumps(_jsonable(summary), indent=1), encoding="utf-8")
    log(f"wrote outputs to {out}")


if __name__ == "__main__":
    main()
