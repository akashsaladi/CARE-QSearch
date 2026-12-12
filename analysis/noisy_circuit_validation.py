#!/usr/bin/env python3
"""Circuit-level noisy simulation of compiled Grover circuits against the analytic noise model.

Circuits
  Model-B (compiled-bitmap) Grover circuits grover_circuit(bitmap_oracle(N, truths), n, k) from
  src/circuits.py for benchmark cells with N in {8, 16, 32}, for every k = 0 .. max(k_opt + 1,
  k_std + 1) at the true M.  The default "budget" subset keeps every N = 8 cell, the N = 16 cells of
  all seeds for K <= 3, seeds 11 and 33 for K = 4 and seed 11 for K = 5, and the N = 32 seed-11 cells
  with K <= 3 (density-matrix cost grows as 4^(n + K); "--subset full" adds the remaining cells:
  N in {8,16} all seeds and N = 32 seed 11, several CPU hours).  Each circuit is transpiled
  to {cx, rz, sx, x} with optimisation level 2 and seed 11 (the settings of src.circuits.count_ops)
  and the transpiled circuit itself is simulated with Qiskit Aer:
    * noiseless statevector: checks success = sin^2((2k+1) theta) and that the flags return to |0>;
    * density matrix with a depolarising error after every one-qubit gate (p1 = p2 / 10, on rz, sx
      and x, i.e. every gate that count_ops counts as one-qubit) and after every CX (p2), for
      p2 in {1e-4, 1e-3, 3e-3}.  save_probabilities on the index register gives the exact
      (shot-free) index distribution.  The symmetric readout error pro = 0.01 on each index qubit is
      then applied exactly as a tensor product of 2x2 confusion matrices (Aer applies readout
      errors only to sampled measurements; a sampled cross-check with Aer's ReadoutError and a
      statevector-trajectory cross-check are included).

Analytic model (shared specification: global depolarising per iteration)
    lambda = (1 - p2)^CX_it (1 - p1)^oneq_it,
    P(k)   = (1 - pro)^n [lambda^k P_k + (1 - lambda^k) M/N] + (1 - (1 - pro)^n) M/N,
  with per-iteration counts from the same transpiled circuit, (counts(k) - counts(0)) / k.  A
  secondary prediction uses the separately compiled oracle + diffusion (the cell_costs.csv counts).
  ECS(k) = C_total(k) / P(k), C_total(k) = k C_it + 2n, C_it = oneq_it + 10 CX_it.

Statistics: the unit of replication is the (dataset, query) cluster; 95% CIs are percentile
cluster-bootstrap intervals (B = 10000, numpy default_rng(20261208), a fresh generator per CI).

Usage (repository root):
    python analysis/noisy_circuit_validation.py [--quick] [--out-dir DIR] [--workers W]
                                                [--subset budget|stratified|full] [--resume]
Outputs in --out-dir (default analysis/results), all prefixed noisysim_:
    noisysim_raw_units.jsonl       raw per-circuit output (counts, index distributions, timings)
    noisysim_rows.csv              one row per (cell, k, p2): simulated and predicted success, ECS
    noisysim_cells.csv             one row per cell
    noisysim_metrics.csv           error metrics by p2 and N with cluster-bootstrap 95% CIs
    noisysim_calibration.csv       binned calibration (predicted versus simulated success)
    noisysim_bestk.csv             best k (argmax success, argmin ECS): model versus simulation
    noisysim_policies.csv          policy k, success and ECS (model and simulation) per (cell, p2)
    noisysim_summary.json          every number quoted from this analysis
    noisysim_validation.png / .pdf figure
    noisysim_run.log               log
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

P2_LEVELS = (1e-4, 1e-3, 3e-3)
P1_RATIO = 0.1
PRO = 0.01
ALPHA = 10.0
BOOT_B = 10000
BOOT_SEED = 20261208
STRAT_SEEDS = (11, 33)
N_SMALL = (8, 16)
N32_SEED = 11
MAIN_POLICIES = ("standard", "exact", "fuse95", "noise_aware")
POLICY_LABELS = {
    "standard": "standard (k_std)",
    "exact": "exact (k_opt)",
    "fuse95": "Fuse-95 (oracle M)",
    "noise_aware": "noise-aware (min ECS, k>=0)",
    "noise_aware_k1": "noise-aware (min ECS, k>=1)",
}
TIE = 1e-12
PREFIX = "noisysim_"

_LOG = {"fh": None}


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG["fh"] is not None:
        _LOG["fh"].write(line + "\n")
        _LOG["fh"].flush()


def p2_label(p2: float) -> str:
    return f"{p2:g}"


# --------------------------------------------------------------------------
# Grover formulas (shared specification)
# --------------------------------------------------------------------------

def grover_params(N: int, M: int) -> tuple[float, int, int, int]:
    theta = math.asin(math.sqrt(M / N))
    k_std = int(math.floor(math.pi / 4.0 * math.sqrt(N / M)))
    k_opt = int(round(math.pi / (4.0 * theta) - 0.5))
    k_max = max(k_opt + 1, k_std + 1)
    return theta, k_std, k_opt, k_max


def p_ideal(theta: float, k: int) -> float:
    return math.sin((2 * k + 1) * theta) ** 2


def fuse95_k(theta: float, k_std: int) -> int:
    """Smallest k (minimum C_total) with P_k >= 0.95 P_{k_std}, ideal success at the true M."""
    target = 0.95 * p_ideal(theta, k_std)
    for k in range(0, k_std + 1):
        if p_ideal(theta, k) >= target:
            return k
    return k_std


def apply_readout(probs: np.ndarray, n: int, pro: float) -> np.ndarray:
    """Exact symmetric readout channel (independent flip with probability pro on each bit)."""
    if pro == 0:
        return np.asarray(probs, float)
    A = np.array([[1.0 - pro, pro], [pro, 1.0 - pro]])
    P = np.asarray(probs, float).reshape([2] * n)
    for ax in range(n):
        P = np.moveaxis(np.tensordot(A, P, axes=([1], [ax])), 0, ax)
    return P.reshape(-1)


def free_memory_gb() -> float | None:
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return st.ullAvailPhys / 2 ** 30
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2 ** 20
    except Exception:  # pragma: no cover - informational only
        return None
    return None


# --------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------

def cell_key(c: dict) -> str:
    return f"{c['dataset']}|{c['query_id']}|{c['seed']}|{c['N']}"


def load_cells(quick: bool, subset: str) -> list[dict]:
    from src.cells import iter_cells
    from src.query_generator import evaluate_condition

    out = []
    for c in iter_cells():
        N, seed, K = int(c["N"]), int(c["seed"]), int(c["K"])
        if quick:
            keep = seed == 11 and (N == 8 or (N == 16 and K == 1))
        elif subset == "budget":
            keep = (N == 8 or (N == 16 and (K <= 3 or (K == 4 and seed in STRAT_SEEDS)
                                            or (K == 5 and seed == N32_SEED)))
                    or (N == 32 and seed == N32_SEED and K <= 3))
        elif subset == "stratified":
            keep = (N in N_SMALL and seed in STRAT_SEEDS) or (N == 32 and seed == N32_SEED)
        else:
            keep = N in N_SMALL or (N == 32 and seed == N32_SEED)
        if not keep:
            continue
        sub = c["sub"]
        truths = [sorted(int(i) for i in sub.index[evaluate_condition(sub, cond).to_numpy(dtype=bool)])
                  for cond in c["conditions"]]
        marked = sorted(int(i) for i in c["marked"])
        inter = set(range(N))
        for t in truths:
            inter &= set(t)
        if inter != set(marked):
            raise RuntimeError(f"conjunction of predicate bitmaps differs from the marked set in {c['query_id']}")
        theta, k_std, k_opt, k_max = grover_params(N, len(marked))
        out.append({
            "dataset": c["dataset"], "query_id": c["query_id"], "K": K, "seed": seed, "N": N,
            "n": int(round(math.log2(N))), "M": len(marked),
            "labels": " | ".join(cond.label() for cond in c["conditions"]),
            "truths": truths, "marked": marked,
            "theta": theta, "k_std": k_std, "k_opt": k_opt, "k_max": k_max,
        })
    return out


def check_against_cell_costs(cells: list[dict]) -> dict:
    """Compare M, marked set and true counts with analysis/results/cell_costs.csv (if present)."""
    path = ROOT / "analysis" / "results" / "cell_costs.csv"
    info = {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "present": path.exists()}
    if not path.exists():
        return info
    import pandas as pd

    cc = pd.read_csv(path)
    cc_idx = {(r.dataset, r.query_id, int(r.seed), int(r.N)): r for r in cc.itertuples(index=False)}
    matched = mism = 0
    for c in cells:
        r = cc_idx.get((c["dataset"], c["query_id"], c["seed"], c["N"]))
        if r is None:
            continue
        matched += 1
        ok = (int(r.M) == c["M"]
              and str(r.marked) == "|".join(str(i) for i in c["marked"])
              and str(r.true_counts) == "|".join(str(len(t)) for t in c["truths"]))
        mism += 0 if ok else 1
        c["cc_oracle"] = {"cx": int(r.B_oracle_cx), "oneq": int(r.B_oracle_oneq), "depth": int(r.B_oracle_depth)}
        c["cc_diff"] = {"cx": int(r.B_diff_cx), "oneq": int(r.B_diff_oneq), "depth": int(r.B_diff_depth)}
    info.update({"cells_matched": matched, "cells_with_mismatched_M_marked_or_counts": mism,
                 "cells_not_found": len(cells) - matched})
    return info


# --------------------------------------------------------------------------
# Worker side (imports qiskit lazily so that spawned workers stay light)
# --------------------------------------------------------------------------

_W: dict = {}


def _imports() -> dict:
    if not _W:
        os.environ["OMP_NUM_THREADS"] = "1"
        from qiskit import ClassicalRegister, transpile
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

        from src import circuits as C

        _W.update(transpile=transpile, AerSimulator=AerSimulator, NoiseModel=NoiseModel,
                  ReadoutError=ReadoutError, depol=depolarizing_error, C=C,
                  ClassicalRegister=ClassicalRegister, nm={})
    return _W


def _noise_model(p2: float, pro: float = 0.0):
    W = _imports()
    key = (float(p2), float(pro))
    if key not in W["nm"]:
        nm = W["NoiseModel"](basis_gates=list(W["C"].BASIS_GATES))
        nm.add_all_qubit_quantum_error(W["depol"](P1_RATIO * p2, 1), ["rz", "sx", "x"])
        nm.add_all_qubit_quantum_error(W["depol"](p2, 2), ["cx"])
        if pro > 0:
            nm.add_all_qubit_readout_error(W["ReadoutError"]([[1.0 - pro, pro], [pro, 1.0 - pro]]))
        W["nm"][key] = nm
    return W["nm"][key]


def _counts(tq) -> dict:
    ops = dict(tq.count_ops())
    extra = set(ops) - {"cx", "rz", "sx", "x", "measure", "barrier", "save_probabilities"}
    if extra:
        raise RuntimeError(f"unexpected gates after transpilation: {sorted(extra)}")
    cx = int(ops.get("cx", 0))
    oneq = int(sum(v for g, v in ops.items() if g not in ("cx", "measure", "barrier", "save_probabilities")))
    return {"cx": cx, "oneq": oneq, "depth": int(tq.depth()), "qubits": int(tq.num_qubits),
            "rz": int(ops.get("rz", 0)), "sx": int(ops.get("sx", 0)), "x": int(ops.get("x", 0))}


def _positions(tq) -> list[int]:
    """Physical position at the end of the circuit of every virtual qubit (index register first)."""
    lay = getattr(tq, "layout", None)
    if lay is None:
        return list(range(tq.num_qubits))
    return [int(q) for q in lay.final_index_layout(filter_ancillas=True)]


def _transpiled_grover(u: dict):
    W = _imports()
    C = W["C"]
    orc = C.bitmap_oracle(u["N"], [set(t) for t in u["truths"]])
    qc = C.grover_circuit(orc, u["n"], u["k"])
    tq = W["transpile"](qc, basis_gates=C.BASIS_GATES, optimization_level=C.OPT_LEVEL,
                        seed_transpiler=C.TRANSPILE_SEED)
    return orc, tq


def run_unit(u: dict) -> dict:
    """Transpile one Grover circuit and simulate it noiselessly and under every p2."""
    W = _imports()
    C = W["C"]
    t0 = time.perf_counter()
    orc, tq = _transpiled_grover(u)
    t_tr = time.perf_counter() - t0
    counts = _counts(tq)
    pos = _positions(tq)
    n, N = u["n"], u["N"]
    marked = u["marked"]

    t1 = time.perf_counter()
    sv = tq.copy()
    sv.save_probabilities(pos, label="p")
    res = W["AerSimulator"](method="statevector", max_parallel_threads=1).run(sv).result()
    p_all = np.asarray(res.data(0)["p"], float)
    succ_sv = float(p_all[marked].sum())
    leak = float(max(0.0, 1.0 - p_all[:N].sum()))
    t_sv = time.perf_counter() - t1

    dm = tq.copy()
    dm.save_probabilities(pos[:n], label="p")
    probs, t_dm = {}, {}
    for p2 in u["p2_levels"]:
        t2 = time.perf_counter()
        sim = W["AerSimulator"](method="density_matrix", noise_model=_noise_model(p2), max_parallel_threads=1)
        r = sim.run(dm).result()
        if not r.success:
            raise RuntimeError(f"density-matrix simulation failed for {u['key']} k={u['k']} p2={p2}")
        probs[p2_label(p2)] = [float(x) for x in np.asarray(r.data(0)["p"], float)]
        t_dm[p2_label(p2)] = time.perf_counter() - t2

    out = {"key": u["key"], "k": u["k"], "counts": counts, "positions": pos,
           "sv_success": succ_sv, "sv_flag_leak": leak, "probs": probs,
           "t_transpile": t_tr, "t_statevector": t_sv, "t_density": t_dm}
    if u.get("table"):
        oc = C.count_ops(orc)
        dc = C.diffusion_counts(n, idle=u["K"])
        out["table"] = {"oracle": oc, "diff": dc}
    return out


def run_check(u: dict) -> dict:
    """Sampled cross-checks for one circuit: Aer ReadoutError and statevector trajectories."""
    W = _imports()
    t0 = time.perf_counter()
    _, tq = _transpiled_grover(u)
    pos = _positions(tq)
    n = u["n"]
    marked = set(u["marked"])
    p2, pro = u["p2"], u["pro"]

    dm = tq.copy()
    dm.save_probabilities(pos[:n], label="p")
    r = W["AerSimulator"](method="density_matrix", noise_model=_noise_model(p2),
                          max_parallel_threads=1).run(dm).result()
    probs = np.asarray(r.data(0)["p"], float)
    exact_no_ro = float(probs[sorted(marked)].sum())
    exact_ro = float(apply_readout(probs, n, pro)[sorted(marked)].sum())

    meas = tq.copy()
    creg = W["ClassicalRegister"](n, "c")
    meas.add_register(creg)
    meas.measure(pos[:n], list(creg))

    def hits(counts: dict) -> int:
        return int(sum(v for b, v in counts.items() if int(b.replace(" ", ""), 2) in marked))

    nm_ro = _noise_model(p2, pro)
    r1 = W["AerSimulator"](method="density_matrix", noise_model=nm_ro, max_parallel_threads=1,
                           seed_simulator=11).run(meas, shots=u["shots_dm"]).result()
    h1 = hits(r1.get_counts())
    t1 = time.perf_counter()
    r2 = W["AerSimulator"](method="statevector", noise_model=nm_ro, max_parallel_threads=1,
                           seed_simulator=11).run(meas, shots=u["shots_traj"]).result()
    h2 = hits(r2.get_counts())
    t_traj = time.perf_counter() - t1

    def z(h: int, s: int, p: float) -> float:
        return float((h / s - p) / math.sqrt(max(p * (1 - p), 1e-300) / s))

    return {"key": u["key"], "k": u["k"], "p2": p2, "pro": pro,
            "exact_success_without_readout": exact_no_ro, "exact_success_with_readout": exact_ro,
            "aer_readout_error_sampled": {"shots": u["shots_dm"], "success": h1 / u["shots_dm"],
                                          "standard_error": math.sqrt(exact_ro * (1 - exact_ro) / u["shots_dm"]),
                                          "z": z(h1, u["shots_dm"], exact_ro)},
            "statevector_trajectories": {"shots": u["shots_traj"], "success": h2 / u["shots_traj"],
                                         "standard_error": math.sqrt(exact_ro * (1 - exact_ro) / u["shots_traj"]),
                                         "z": z(h2, u["shots_traj"], exact_ro), "seconds": t_traj},
            "seconds": time.perf_counter() - t0}


def _dispatch(task: tuple[str, dict]) -> tuple[str, dict]:
    kind, u = task
    if kind == "unit":
        return kind, run_unit(u)
    return kind, run_check(u)


# --------------------------------------------------------------------------
# Statistics helpers
# --------------------------------------------------------------------------

def cluster_boot(df, value_col: str, B: int = BOOT_B, seed: int = BOOT_SEED) -> tuple[float, float, float]:
    """Mean of value_col with a percentile cluster-bootstrap 95% CI over (dataset, query) clusters."""
    d = df[["dataset", "query_id", value_col]].dropna()
    if d.empty:
        return float("nan"), float("nan"), float("nan")
    g = d.groupby(["dataset", "query_id"])[value_col].agg(["sum", "count"])
    sums, cnts = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    est = float(sums.sum() / cnts.sum())
    nc = len(sums)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, nc, size=(B, nc))
    w = np.zeros((B, nc))
    np.add.at(w, (np.repeat(np.arange(B), nc), draws.ravel()), 1.0)
    boot = (w @ sums) / (w @ cnts)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return est, float(lo), float(hi)


def ci_dict(t: tuple[float, float, float], nd: int = 6) -> dict:
    return {"mean": _r(t[0], nd), "ci95": [_r(t[1], nd), _r(t[2], nd)]}


def _r(x, nd: int = 6):
    if x is None:
        return None
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return x
    if not math.isfinite(xf):
        return None
    return round(xf, nd)


def _argbest(vals: list[float], maximise: bool) -> int:
    a = np.asarray(vals, float)
    if maximise:
        best = a.max()
        return int(np.flatnonzero(a >= best - TIE * max(1.0, abs(best)))[0])
    best = a.min()
    return int(np.flatnonzero(a <= best + TIE * max(1.0, abs(best)))[0])


def _sign(x: float, scale: float) -> int:
    if abs(x) <= TIE * max(1.0, scale):
        return 0
    return 1 if x > 0 else -1


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------

def build_rows(cells: list[dict], results: dict) -> tuple["pd.DataFrame", "pd.DataFrame"]:
    import pandas as pd

    rows, cell_rows = [], []
    for c in cells:
        key = cell_key(c)
        if any((key, k) not in results for k in range(c["k_max"] + 1)):
            continue
        n, N, M, theta = c["n"], c["N"], c["M"], c["theta"]
        mN = M / N
        r0 = results[(key, 0)]
        cx0, oq0 = r0["counts"]["cx"], r0["counts"]["oneq"]
        tab = results[(key, 1)].get("table")
        tab_cx = tab["oracle"]["cx"] + tab["diff"]["cx"]
        tab_oq = tab["oracle"]["oneq"] + tab["diff"]["oneq"]
        r1 = results[(key, 1)]["counts"]
        cr = {k: c[k] for k in ("dataset", "query_id", "K", "seed", "N", "n", "M", "labels", "k_std", "k_opt", "k_max")}
        cr.update({"M_over_N": mN, "theta": theta, "fuse95_k": fuse95_k(theta, c["k_std"]),
                   "table_oracle_cx": tab["oracle"]["cx"], "table_oracle_oneq": tab["oracle"]["oneq"],
                   "table_diff_cx": tab["diff"]["cx"], "table_diff_oneq": tab["diff"]["oneq"],
                   "table_it_cx": tab_cx, "table_it_oneq": tab_oq,
                   "circuit_it_cx_k1": r1["cx"] - cx0, "circuit_it_oneq_k1": r1["oneq"] - oq0,
                   "qubits": r1["qubits"],
                   "cc_oracle_cx": c.get("cc_oracle", {}).get("cx"), "cc_oracle_oneq": c.get("cc_oracle", {}).get("oneq"),
                   "cc_diff_cx": c.get("cc_diff", {}).get("cx"), "cc_diff_oneq": c.get("cc_diff", {}).get("oneq")})
        cell_rows.append(cr)
        for k in range(c["k_max"] + 1):
            r = results[(key, k)]
            P_id = p_ideal(theta, k)
            cxk, oqk = r["counts"]["cx"], r["counts"]["oneq"]
            dcx, doq = cxk - cx0, oqk - oq0
            C_total = doq + ALPHA * dcx + 2 * n
            C_total_tab = k * (tab_oq + ALPHA * tab_cx) + 2 * n
            ro = (1.0 - PRO) ** n
            for p2 in P2_LEVELS:
                p1 = P1_RATIO * p2
                lamk = (1.0 - p2) ** dcx * (1.0 - p1) ** doq
                lam_all = (1.0 - p2) ** cxk * (1.0 - p1) ** oqk
                lamk_tab = ((1.0 - p2) ** tab_cx * (1.0 - p1) ** tab_oq) ** k
                # Aer's depolarizing_error(p) replaces the state by the maximally mixed one with probability p,
                # which leaves it unchanged with probability p/4 (one qubit) or p/16 (two qubits)
                lamk_eff = (1.0 - 15.0 / 16.0 * p2) ** dcx * (1.0 - 0.75 * p1) ** doq
                pm_noro = lamk * P_id + (1.0 - lamk) * mN
                pm = ro * pm_noro + (1.0 - ro) * mN
                pm_tab = ro * (lamk_tab * P_id + (1.0 - lamk_tab) * mN) + (1.0 - ro) * mN
                pm_eff = ro * (lamk_eff * P_id + (1.0 - lamk_eff) * mN) + (1.0 - ro) * mN
                probs = np.asarray(r["probs"][p2_label(p2)], float)
                ps_noro = float(probs[c["marked"]].sum())
                ps = float(apply_readout(probs, n, PRO)[c["marked"]].sum())
                s_err = (ps_noro - lam_all * r["sv_success"]) / (1.0 - lam_all) if k >= 1 else float("nan")
                rows.append({
                    "dataset": c["dataset"], "query_id": c["query_id"], "K": c["K"], "seed": c["seed"],
                    "N": N, "n": n, "M": M, "M_over_N": mN, "k": k, "p2": p2, "p1": p1, "pro": PRO,
                    "k_std": c["k_std"], "k_opt": c["k_opt"], "k_max": c["k_max"],
                    "cx": cxk, "oneq": oqk, "depth": r["counts"]["depth"], "qubits": r["counts"]["qubits"],
                    "cx_iter_total": dcx, "oneq_iter_total": doq,
                    "cx_it": dcx / k if k else float("nan"), "oneq_it": doq / k if k else float("nan"),
                    "lambda_k": lamk, "lambda_all_gates": lam_all, "lambda_k_table": lamk_tab,
                    "P_ideal": P_id, "P_statevector": r["sv_success"], "flag_leak": r["sv_flag_leak"],
                    "P_model_noRO": pm_noro, "P_model": pm, "P_model_table": pm_tab,
                    "P_sim_noRO": ps_noro, "P_sim": ps,
                    "err": ps - pm, "abs_err": abs(ps - pm),
                    "err_noRO": ps_noro - pm_noro, "abs_err_noRO": abs(ps_noro - pm_noro),
                    "err_table": ps - pm_tab, "abs_err_table": abs(ps - pm_tab),
                    "lambda_k_eff": lamk_eff, "P_model_eff": pm_eff,
                    "err_eff": ps - pm_eff, "abs_err_eff": abs(ps - pm_eff),
                    "err_gate_part": ro * (ps_noro - pm_noro),
                    "err_readout_part": ps - (ro * ps_noro + (1.0 - ro) * mN),
                    "S_err": s_err, "S_err_minus_MN": s_err - mN if k >= 1 else float("nan"),
                    "C_total": C_total, "C_total_table": C_total_tab,
                    "ECS_model": C_total / pm, "ECS_sim": C_total / ps,
                })
    return pd.DataFrame(rows), pd.DataFrame(cell_rows)


def error_metrics(rows) -> "pd.DataFrame":
    import pandas as pd

    out = []
    d1 = rows[rows["k"] >= 1]
    groups = [(p2, N) for p2 in P2_LEVELS for N in sorted(d1["N"].unique())] + [(p2, "all") for p2 in P2_LEVELS]
    for p2, N in groups:
        d = d1[(d1["p2"] == p2) & ((d1["N"] == N) if N != "all" else True)]
        if d.empty:
            continue
        mae = cluster_boot(d, "abs_err")
        bias = cluster_boot(d, "err")
        mae_noro = cluster_boot(d, "abs_err_noRO")
        bias_noro = cluster_boot(d, "err_noRO")
        mae_tab = cluster_boot(d, "abs_err_table")
        mae_eff = cluster_boot(d, "abs_err_eff")
        bias_eff = cluster_boot(d, "err_eff")
        dexc = cluster_boot(d, "S_err_minus_MN")
        x, y = d["P_model"].to_numpy(), d["P_sim"].to_numpy()
        slope, icpt = (np.polyfit(x, y, 1) if np.ptp(x) > 0 else (float("nan"), float("nan")))
        imax = int(np.argmax(np.abs(d["err"].to_numpy())))
        worst = d.iloc[imax]
        out.append({
            "p2": p2, "N": N, "n_cells": int(d.groupby(["dataset", "query_id", "seed", "N"]).ngroups),
            "n_rows": int(len(d)), "n_clusters": int(d.groupby(["dataset", "query_id"]).ngroups),
            "MAE": mae[0], "MAE_lo": mae[1], "MAE_hi": mae[2],
            "bias": bias[0], "bias_lo": bias[1], "bias_hi": bias[2],
            "RMSE": float(np.sqrt(np.mean(d["err"] ** 2))),
            "max_abs_err": float(np.abs(d["err"]).max()),
            "worst_cell": f"{worst['dataset']}|{worst['query_id']}|seed{worst['seed']}|N{worst['N']}|k{worst['k']}",
            "worst_err": float(worst["err"]),
            "MAE_noRO": mae_noro[0], "MAE_noRO_lo": mae_noro[1], "MAE_noRO_hi": mae_noro[2],
            "bias_noRO": bias_noro[0], "bias_noRO_lo": bias_noro[1], "bias_noRO_hi": bias_noro[2],
            "bias_gate_part": float(d["err_gate_part"].mean()),
            "bias_readout_part": float(d["err_readout_part"].mean()),
            "MAE_table_counts": mae_tab[0], "MAE_table_counts_lo": mae_tab[1], "MAE_table_counts_hi": mae_tab[2],
            "MAE_eff": mae_eff[0], "MAE_eff_lo": mae_eff[1], "MAE_eff_hi": mae_eff[2],
            "bias_eff": bias_eff[0], "bias_eff_lo": bias_eff[1], "bias_eff_hi": bias_eff[2],
            "calib_slope": float(slope), "calib_intercept": float(icpt),
            "mean_P_model": float(d["P_model"].mean()), "mean_P_sim": float(d["P_sim"].mean()),
            "mean_lambda_k": float(d["lambda_k"].mean()),
            "error_branch_excess": dexc[0], "error_branch_excess_lo": dexc[1], "error_branch_excess_hi": dexc[2],
            "share_sim_above_model": float((d["err"] > 0).mean()),
        })
    return pd.DataFrame(out)


def calibration_table(rows) -> "pd.DataFrame":
    import pandas as pd

    d1 = rows[rows["k"] >= 1]
    edges = np.linspace(0.0, 1.0, 11)
    out = []
    for p2 in P2_LEVELS:
        d = d1[d1["p2"] == p2]
        b = np.clip(np.digitize(d["P_model"].to_numpy(), edges) - 1, 0, 9)
        for i in range(10):
            s = d[b == i]
            if s.empty:
                continue
            out.append({"p2": p2, "bin_lo": edges[i], "bin_hi": edges[i + 1], "n_rows": int(len(s)),
                        "mean_P_model": float(s["P_model"].mean()), "mean_P_sim": float(s["P_sim"].mean()),
                        "mean_err": float(s["err"].mean())})
    return pd.DataFrame(out)


def best_k_table(rows) -> "pd.DataFrame":
    import pandas as pd

    out = []
    for (ds, q, seed, N, p2), d in rows.groupby(["dataset", "query_id", "seed", "N", "p2"], sort=False):
        d = d.sort_values("k")
        Pm, Ps = d["P_model"].tolist(), d["P_sim"].tolist()
        Em, Es = d["ECS_model"].tolist(), d["ECS_sim"].tolist()
        rec = {"dataset": ds, "query_id": q, "seed": seed, "N": N, "p2": p2, "K": int(d["K"].iloc[0]),
               "M": int(d["M"].iloc[0]), "k_max": int(d["k_max"].iloc[0])}
        km, ks = _argbest(Pm, True), _argbest(Ps, True)
        rec.update({"kP_model": km, "kP_sim": ks, "kP_agree": km == ks,
                    "kP_regret": Ps[ks] - Ps[km], "kP_model_gap": Pm[km] - Pm[ks]})
        km, ks = _argbest(Em, False), _argbest(Es, False)
        rec.update({"kECS0_model": km, "kECS0_sim": ks, "kECS0_agree": km == ks,
                    "kECS0_regret_rel": Es[km] / Es[ks] - 1.0})
        km1, ks1 = 1 + _argbest(Em[1:], False), 1 + _argbest(Es[1:], False)
        rec.update({"kECS1_model": km1, "kECS1_sim": ks1, "kECS1_agree": km1 == ks1,
                    "kECS1_regret_rel": Es[km1] / Es[ks1] - 1.0})
        out.append(rec)
    return pd.DataFrame(out)


def policy_tables(rows, cells_df):
    """Per (cell, p2): policy k, success and ECS under the model and in simulation; ranking agreement."""
    import pandas as pd

    pol_rows, rank_rows = [], []
    fz = {(r.dataset, r.query_id, int(r.seed), int(r.N)): int(r.fuse95_k) for r in cells_df.itertuples(index=False)}
    for (ds, q, seed, N, p2), d in rows.groupby(["dataset", "query_id", "seed", "N", "p2"], sort=False):
        d = d.sort_values("k").reset_index(drop=True)
        Em = d["ECS_model"].tolist()
        kp = {"standard": int(d["k_std"].iloc[0]), "exact": int(d["k_opt"].iloc[0]),
              "fuse95": fz[(ds, q, int(seed), int(N))],
              "noise_aware": _argbest(Em, False), "noise_aware_k1": 1 + _argbest(Em[1:], False)}
        vals = {}
        for pol, k in kp.items():
            r = d.iloc[k]
            vals[pol] = {"k": k, "P_model": r["P_model"], "P_sim": r["P_sim"],
                         "ECS_model": r["ECS_model"], "ECS_sim": r["ECS_sim"], "C_total": r["C_total"]}
            pol_rows.append({"dataset": ds, "query_id": q, "seed": seed, "N": N, "p2": p2, "policy": pol,
                             "K": int(d["K"].iloc[0]), "M": int(d["M"].iloc[0]), **vals[pol]})
        for variant, pols in (("k>=0", MAIN_POLICIES),
                              ("k>=1", ("standard", "exact", "fuse95", "noise_aware_k1"))):
            for metric, mcol, scol in (("success", "P_model", "P_sim"), ("ECS", "ECS_model", "ECS_sim")):
                n_pairs = n_agree = n_material = 0
                worst_gap = 0.0
                for i in range(len(pols)):
                    for j in range(i + 1, len(pols)):
                        a, b = vals[pols[i]], vals[pols[j]]
                        if a["k"] == b["k"]:
                            continue
                        n_pairs += 1
                        dm, dsim = a[mcol] - b[mcol], a[scol] - b[scol]
                        scale = max(abs(a[mcol]), abs(b[mcol]))
                        ok = _sign(dm, scale) == _sign(dsim, max(abs(a[scol]), abs(b[scol])))
                        n_agree += int(ok)
                        if not ok:
                            rel = abs(dsim) if metric == "success" else abs(dsim) / max(abs(a[scol]), abs(b[scol]))
                            worst_gap = max(worst_gap, rel)
                            n_material += int(rel > (0.01 if metric == "success" else 0.01))
                best_m = {p for p in pols if _sign(vals[p][mcol] - (max if metric == "success" else min)(vals[x][mcol] for x in pols), 1.0) == 0}
                best_s = {p for p in pols if _sign(vals[p][scol] - (max if metric == "success" else min)(vals[x][scol] for x in pols), 1.0) == 0}
                rank_rows.append({"dataset": ds, "query_id": q, "seed": seed, "N": N, "p2": p2,
                                  "variant": variant, "metric": metric, "n_pairs_distinct_k": n_pairs,
                                  "n_pairs_agree": n_agree, "ranking_identical": n_agree == n_pairs,
                                  "n_material_disagreements": n_material, "largest_disagreement": worst_gap,
                                  "best_set_identical": best_m == best_s})
    return pd.DataFrame(pol_rows), pd.DataFrame(rank_rows)


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------

N_COLORS = {8: "#257de0", 16: "#f47230", 32: "#00b894"}
N_MARKERS = {8: "o", 16: "s", 32: "^"}
P2_GREYS = {1e-4: "#a6a6a6", 1e-3: "#666666", 3e-3: "#191919"}
IDEAL_COLOR = "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def representative_cells(rows) -> list[tuple]:
    """Two cells with the most iterations: one with N = 16 and the largest N available above it
    (N = 32 in the full run); ties broken by larger K, then by dataset, query and seed."""
    cand = rows[(rows["p2"] == P2_LEVELS[0]) & (rows["k"] == 0)].copy()
    cand = cand.sort_values(["k_max", "K", "dataset", "query_id", "seed"], ascending=[False, False, True, True, True])
    reps = []
    Ns = sorted(cand["N"].unique())
    for N in ([16, max(Ns)] if (16 in Ns and max(Ns) > 16) else Ns[-2:]):
        s = cand[cand["N"] == N]
        if not s.empty:
            r = s.iloc[0]
            reps.append((r["dataset"], r["query_id"], int(r["seed"]), int(r["N"])))
    return reps


def make_figure(rows, metrics, out_dir: Path) -> list[str]:
    os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TEMP", "/tmp")) / "noisysim_mpl"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.edgecolor": "#c2c2c2",
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "font.family": "sans-serif"})
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 5.3))
    d1 = rows[rows["k"] >= 1]
    Ns = sorted(d1["N"].unique())
    letters = "abcdef"
    for j, p2 in enumerate(P2_LEVELS):
        ax = axes[0, j]
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--", zorder=1)
        for N in Ns:
            s = d1[(d1["p2"] == p2) & (d1["N"] == N)]
            ax.scatter(s["P_model"], s["P_sim"], s=9, marker=N_MARKERS.get(N, "o"), color=N_COLORS.get(N, INK),
                       edgecolors="white", linewidths=0.3, alpha=0.9, label=f"N = {N}", zorder=2)
        m = metrics[(metrics["p2"] == p2) & (metrics["N"] == "all")]
        if not m.empty:
            mm = m.iloc[0]
            ax.text(0.03, 0.97, f"MAE {mm['MAE']:.3f}\nbias {mm['bias']:+.3f}", transform=ax.transAxes,
                    va="top", ha="left", fontsize=6.5, color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(f"({letters[j]}) p2 = {p2:g}, p1 = p2/10, pro = {PRO:g}")
        ax.set_xlabel("analytic model success")
        if j == 0:
            ax.set_ylabel("circuit-simulated success")
            ax.legend(loc="lower right", frameon=False, handletextpad=0.2)
    reps = representative_cells(rows)
    for j, rep in enumerate(reps[:2]):
        ax = axes[1, j]
        ds, q, seed, N = rep
        s = rows[(rows["dataset"] == ds) & (rows["query_id"] == q) & (rows["seed"] == seed) & (rows["N"] == N)]
        s0 = s[s["p2"] == P2_LEVELS[0]].sort_values("k")
        ax.plot(s0["k"], s0["P_ideal"], color=IDEAL_COLOR, lw=1.0, ls=":", marker="D", ms=3.0, label="noiseless")
        for p2 in P2_LEVELS:
            sp = s[s["p2"] == p2].sort_values("k")
            ax.plot(sp["k"], sp["P_model"], color=P2_GREYS[p2], lw=1.2)
            ax.plot(sp["k"], sp["P_sim"], color=P2_GREYS[p2], lw=0, marker="o", ms=3.6,
                    markeredgecolor="white", markeredgewidth=0.4)
        ax.axhline(float(s0["M_over_N"].iloc[0]), color=INK2, lw=0.6, ls="--")
        ax.set_ylim(0, 1.02)
        ax.set_xticks(sorted(s0["k"].unique()))
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        K = int(s0["K"].iloc[0])
        M = int(s0["M"].iloc[0])
        ax.set_title(f"({letters[3 + j]}) {ds} {q.split('_')[-1]}, seed {seed}\nN = {N}, M = {M}, K = {K}")
        ax.set_xlabel("Grover iterations k")
        if j == 0:
            ax.set_ylabel("success probability")
            handles = [Line2D([], [], color=IDEAL_COLOR, ls=":", marker="D", ms=3, lw=1.0, label="noiseless")]
            handles += [Line2D([], [], color=P2_GREYS[p2], lw=1.2, marker="o", ms=3.6, markeredgecolor="white",
                               label=f"p2 = {p2:g}") for p2 in P2_LEVELS]
            handles += [Line2D([], [], color=INK2, lw=1.2, label="line: model"),
                        Line2D([], [], color=INK2, lw=0, marker="o", ms=3.6, label="dot: simulation")]
            fig.legend(handles=handles, loc="lower center", frameon=False, ncol=6, handlelength=1.8,
                       bbox_to_anchor=(0.5, 0.0))
        ax.text(0.02, float(s0["M_over_N"].iloc[0]) + 0.02, "M/N", color=INK2, fontsize=6,
                transform=ax.get_yaxis_transform())
    ax = axes[1, 2]
    for N in Ns:
        s = d1[d1["N"] == N]
        ax.scatter(1 - s["lambda_k"], s["err"], s=8, marker=N_MARKERS.get(N, "o"), color=N_COLORS.get(N, INK),
                   edgecolors="white", linewidths=0.3, alpha=0.85, label=f"N = {N}")
    ax.axhline(0, color=INK2, lw=0.8, ls="--")
    ax.set_xlim(0, 1)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel(r"weight of the error branch, $1-\lambda^k$")
    ax.set_ylabel("simulated minus model success")
    ax.set_title("(f) residual, all p2 levels, k >= 1")
    ax.legend(loc="lower left", frameon=False, handletextpad=0.2)
    fig.tight_layout(w_pad=0.8, h_pad=1.0, rect=(0, 0.05, 1, 1))
    paths = []
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        p = out_dir / f"{PREFIX}validation.{ext}"
        fig.savefig(p, **kw)
        paths.append(str(p))
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="fast subset: N = 8 (seed 11) and N = 16 (seed 11, K = 1)")
    ap.add_argument("--out-dir", default=str(ROOT / "analysis" / "results"))
    ap.add_argument("--workers", type=int, default=0, help="worker processes (0 = 2, or 1 if free memory < 1.5 GB)")
    ap.add_argument("--subset", choices=("budget", "stratified", "full"), default="budget",
                    help=("budget (default): N = 8 all seeds; N = 16 all seeds for K <= 3, seeds 11 and 33 for "
                          "K = 4, seed 11 for K = 5; N = 32 seed 11 for K <= 3.  stratified: seeds 11 and 33 for "
                          "N in {8,16} plus N = 32 seed 11.  full: N in {8,16} all seeds plus N = 32 seed 11 "
                          "(several CPU hours: density matrices of 9-10 qubits)"))
    ap.add_argument("--resume", action="store_true", help="reuse finished circuits from noisysim_raw_units.jsonl")
    ap.add_argument("--shots-check", type=int, default=0, help="shots for the sampled cross-checks (0 = default)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _LOG["fh"] = open(out_dir / f"{PREFIX}run.log", "a" if args.resume else "w", encoding="utf-8")
    t_start = time.time()
    mem = free_memory_gb()
    workers = args.workers if args.workers > 0 else (1 if (mem is not None and mem < 1.5) else 2)
    log(f"noisy circuit validation: quick={args.quick} subset={args.subset} workers={workers} "
        f"free_memory_GB={mem if mem is None else round(mem, 2)} out_dir={out_dir}")

    import pandas as pd

    t0 = time.time()
    cells = load_cells(args.quick, args.subset)
    log(f"{len(cells)} cells selected in {time.time() - t0:.1f}s")
    cc_info = check_against_cell_costs(cells)
    log(f"cell_costs.csv check: {cc_info}")

    raw_path = out_dir / f"{PREFIX}raw_units.jsonl"
    results: dict = {}
    if args.resume and raw_path.exists():
        with open(raw_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("type") == "unit" and all(p2_label(p) in r["probs"] for p in P2_LEVELS):
                    results[(r["key"], r["k"])] = r
        log(f"resume: {len(results)} circuits reused")
    raw_fh = open(raw_path, "a" if args.resume else "w", encoding="utf-8")

    n_reused = len(results)
    tasks, unit_est = [], {}
    for c in cells:
        for k in range(c["k_max"] + 1):
            if (cell_key(c), k) in results:
                continue
            u = {"key": cell_key(c), "N": c["N"], "n": c["n"], "K": c["K"], "truths": c["truths"],
                 "marked": c["marked"], "k": k, "p2_levels": list(P2_LEVELS), "table": k == 1}
            tasks.append(("unit", u))
            # rough cost proxy: iterations x oracle size x density-matrix size
            unit_est[(u["key"], k)] = (k + 0.2) * c["N"] * c["K"] * 4.0 ** (c["n"] + c["K"])
    # sampled cross-check on the representative N = 16 cell (largest k_max, then K) at k_opt, p2 = 1e-3
    pool16 = sorted([c for c in cells if c["N"] == 16 and c["K"] <= 3] or cells,
                    key=lambda c: (-min(c["k_opt"], 1), -c["K"], -c["k_opt"], c["dataset"], c["query_id"], c["seed"]))
    cc0 = pool16[0]
    shots_dm = args.shots_check or (20000 if args.quick else 200000)
    shots_traj = max(400, shots_dm // 100)
    check_u = {"key": cell_key(cc0), "N": cc0["N"], "n": cc0["n"], "K": cc0["K"], "truths": cc0["truths"],
               "marked": cc0["marked"], "k": max(1, cc0["k_opt"]), "p2": 1e-3, "pro": PRO,
               "shots_dm": shots_dm, "shots_traj": shots_traj}
    tasks.sort(key=lambda t: -unit_est[(t[1]["key"], t[1]["k"])])
    tasks = [("check", check_u)] + tasks
    log(f"{len(tasks) - 1} circuits to simulate ({n_reused} reused), each under {len(P2_LEVELS)} noise levels "
        f"plus noiseless; sampled cross-check with {shots_dm} + {shots_traj} shots")

    check_res = None
    t_sim0 = time.time()
    done_est, tot_est = 0.0, float(sum(unit_est.values())) or 1.0
    cpu_seconds = 0.0

    def handle(kind: str, r: dict) -> None:
        nonlocal check_res, done_est, cpu_seconds
        if kind == "check":
            check_res = r
            raw_fh.write(json.dumps({"type": "check", **r}) + "\n")
            raw_fh.flush()
            log(f"cross-check done in {r['seconds']:.1f}s: {json.dumps(r)}")
            return
        results[(r["key"], r["k"])] = r
        raw_fh.write(json.dumps({"type": "unit", **r}) + "\n")
        raw_fh.flush()
        cpu_seconds += r["t_transpile"] + r["t_statevector"] + sum(r["t_density"].values())

    n_done = 0
    if workers <= 1:
        for task in tasks:
            kind, r = _dispatch(task)
            handle(kind, r)
            n_done += 1
            if kind == "unit":
                done_est += unit_est[(r["key"], r["k"])]
            if n_done % 10 == 0 or n_done == len(tasks):
                el = time.time() - t_sim0
                log(f"progress {n_done}/{len(tasks)} circuits, {el:.0f}s elapsed, "
                    f"~{100 * done_est / tot_est:.0f}% of estimated work")
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_dispatch, t): t for t in tasks}
            for f in as_completed(futs):
                kind, r = f.result()
                handle(kind, r)
                n_done += 1
                if kind == "unit":
                    done_est += unit_est[(r["key"], r["k"])]
                if n_done % 10 == 0 or n_done == len(tasks):
                    el = time.time() - t_sim0
                    log(f"progress {n_done}/{len(tasks)} circuits, {el:.0f}s elapsed, "
                        f"~{100 * done_est / tot_est:.0f}% of estimated work")
    raw_fh.close()
    t_sim = time.time() - t_sim0
    log(f"simulation finished in {t_sim:.0f}s wall ({cpu_seconds:.0f}s summed over circuits)")

    # ---------------- analysis ----------------
    rows, cells_df = build_rows(cells, results)
    n_cells_done = int(len(cells_df))
    rows.to_csv(out_dir / f"{PREFIX}rows.csv", index=False)
    cells_df.to_csv(out_dir / f"{PREFIX}cells.csv", index=False)
    metrics = error_metrics(rows)
    metrics.to_csv(out_dir / f"{PREFIX}metrics.csv", index=False)
    calib = calibration_table(rows)
    calib.to_csv(out_dir / f"{PREFIX}calibration.csv", index=False)
    bestk = best_k_table(rows)
    bestk.to_csv(out_dir / f"{PREFIX}bestk.csv", index=False)
    pol, rank = policy_tables(rows, cells_df)
    pol.to_csv(out_dir / f"{PREFIX}policies.csv", index=False)
    rank.to_csv(out_dir / f"{PREFIX}policy_ranking.csv", index=False)
    fig_paths = make_figure(rows, metrics, out_dir)

    # ---------------- summary ----------------
    import importlib.metadata as md

    def ver(p: str) -> str | None:
        try:
            return md.version(p)
        except md.PackageNotFoundError:
            return None

    per_unit = list(results.values())
    sv_dev = float((rows["P_statevector"] - rows["P_ideal"]).abs().max())
    k0 = rows[rows["k"] == 0]
    one = rows[rows["k"] >= 1]
    ratio_cx = (cells_df["circuit_it_cx_k1"] / cells_df["table_it_cx"])
    ratio_oq = (cells_df["circuit_it_oneq_k1"] / cells_df["table_it_oneq"])
    # per-iteration counts from (counts(k) - counts(0)) / k relative to the separately compiled pieces
    merged = one.merge(cells_df[["dataset", "query_id", "seed", "N", "table_it_cx", "table_it_oneq"]],
                       on=["dataset", "query_id", "seed", "N"])
    rcx_all = merged["cx_it"] / merged["table_it_cx"]
    roq_all = merged["oneq_it"] / merged["table_it_oneq"]
    cc_match = None
    if "cc_oracle_cx" in cells_df and cells_df["cc_oracle_cx"].notna().any():
        dd = cells_df.dropna(subset=["cc_oracle_cx"])
        cc_match = {
            "cells_compared": int(len(dd)),
            "oracle_cx_equal": int((dd["cc_oracle_cx"] == dd["table_oracle_cx"]).sum()),
            "oracle_oneq_equal": int((dd["cc_oracle_oneq"] == dd["table_oracle_oneq"]).sum()),
            "diffusion_cx_equal": int((dd["cc_diff_cx"] == dd["table_diff_cx"]).sum()),
            "diffusion_oneq_equal": int((dd["cc_diff_oneq"] == dd["table_diff_oneq"]).sum()),
        }

    def metric_block(m) -> dict:
        return {
            "n_cells": int(m["n_cells"]), "n_rows_k_ge_1": int(m["n_rows"]), "n_clusters": int(m["n_clusters"]),
            "MAE": {"mean": _r(m["MAE"]), "ci95": [_r(m["MAE_lo"]), _r(m["MAE_hi"])]},
            "bias_sim_minus_model": {"mean": _r(m["bias"]), "ci95": [_r(m["bias_lo"]), _r(m["bias_hi"])]},
            "RMSE": _r(m["RMSE"]), "max_abs_error": _r(m["max_abs_err"]),
            "worst_case": {"row": m["worst_cell"], "error": _r(m["worst_err"])},
            "share_sim_above_model": _r(m["share_sim_above_model"], 4),
            "MAE_without_readout": {"mean": _r(m["MAE_noRO"]), "ci95": [_r(m["MAE_noRO_lo"]), _r(m["MAE_noRO_hi"])]},
            "bias_without_readout": {"mean": _r(m["bias_noRO"]), "ci95": [_r(m["bias_noRO_lo"]), _r(m["bias_noRO_hi"])]},
            "bias_decomposition": {"gate_noise_part": _r(m["bias_gate_part"]), "readout_part": _r(m["bias_readout_part"])},
            "MAE_with_table_counts": {"mean": _r(m["MAE_table_counts"]),
                                      "ci95": [_r(m["MAE_table_counts_lo"]), _r(m["MAE_table_counts_hi"])]},
            "effective_rate_model_MAE": {"mean": _r(m["MAE_eff"]), "ci95": [_r(m["MAE_eff_lo"]), _r(m["MAE_eff_hi"])]},
            "effective_rate_model_bias": {"mean": _r(m["bias_eff"]), "ci95": [_r(m["bias_eff_lo"]), _r(m["bias_eff_hi"])]},
            "calibration_ols": {"slope": _r(m["calib_slope"], 4), "intercept": _r(m["calib_intercept"], 4)},
            "mean_P_model": _r(m["mean_P_model"]), "mean_P_sim": _r(m["mean_P_sim"]),
            "mean_lambda_k": _r(m["mean_lambda_k"]),
            "error_branch_success_minus_M_over_N": {"mean": _r(m["error_branch_excess"]),
                                                     "ci95": [_r(m["error_branch_excess_lo"]),
                                                              _r(m["error_branch_excess_hi"])]},
        }

    acc = {}
    for p2 in P2_LEVELS:
        acc[p2_label(p2)] = {str(N): metric_block(m) for N, m in
                             ((r["N"], r) for _, r in metrics[metrics["p2"] == p2].iterrows())}

    def rate(df, col, extra=None) -> dict:
        d = df if extra is None else df[extra]
        e = cluster_boot(d.assign(_v=d[col].astype(float)), "_v")
        return {"rate": _r(e[0], 4), "ci95": [_r(e[1], 4), _r(e[2], 4)], "n": int(len(d))}

    bk = {}
    for p2 in P2_LEVELS:
        b = bestk[bestk["p2"] == p2]
        blk = {}
        for N in ["all"] + sorted(b["N"].unique().tolist()):
            s = b if N == "all" else b[b["N"] == N]
            blk[str(N)] = {
                "argmax_success_agreement": rate(s, "kP_agree"),
                "argmax_success_regret_mean": _r(s["kP_regret"].mean()),
                "argmax_success_regret_max": _r(s["kP_regret"].max()),
                "argmin_ECS_k_ge_0_agreement": rate(s, "kECS0_agree"),
                "argmin_ECS_k_ge_0_model_choice_counts": {str(k): int(v) for k, v in s["kECS0_model"].value_counts().sort_index().items()},
                "argmin_ECS_k_ge_1_agreement": rate(s, "kECS1_agree"),
                "argmin_ECS_k_ge_1_relative_regret_mean": _r(s["kECS1_regret_rel"].mean()),
                "argmin_ECS_k_ge_1_relative_regret_max": _r(s["kECS1_regret_rel"].max()),
            }
        bk[p2_label(p2)] = blk
    # disagreement details for argmax success
    dis = bestk[~bestk["kP_agree"]]
    bk["argmax_success_disagreements"] = [
        {"cell": f"{r.dataset}|{r.query_id}|seed{r.seed}|N{r.N}", "p2": r.p2, "k_model": int(r.kP_model),
         "k_sim": int(r.kP_sim), "sim_regret": _r(r.kP_regret), "model_gap": _r(r.kP_model_gap)}
        for r in dis.itertuples(index=False)][:60]

    pol_summary = {}
    for p2 in P2_LEVELS:
        pp = pol[pol["p2"] == p2]
        blk = {}
        for name in list(MAIN_POLICIES) + ["noise_aware_k1"]:
            s = pp[pp["policy"] == name]
            blk[name] = {
                "label": POLICY_LABELS[name],
                "mean_k": _r(s["k"].mean(), 4),
                "mean_success_model": ci_dict(cluster_boot(s, "P_model")),
                "mean_success_sim": ci_dict(cluster_boot(s, "P_sim")),
                "geomean_ECS_model": _r(float(np.exp(np.log(s["ECS_model"]).mean())), 2),
                "geomean_ECS_sim": _r(float(np.exp(np.log(s["ECS_sim"]).mean())), 2),
                "mean_ECS_model": _r(s["ECS_model"].mean(), 2), "mean_ECS_sim": _r(s["ECS_sim"].mean(), 2),
            }
        for variant, pols in (("k>=0", MAIN_POLICIES), ("k>=1", ("standard", "exact", "fuse95", "noise_aware_k1"))):
            ms = {p: blk[p]["mean_success_model"]["mean"] for p in pols}
            ss = {p: blk[p]["mean_success_sim"]["mean"] for p in pols}
            me = {p: blk[p]["geomean_ECS_model"] for p in pols}
            se = {p: blk[p]["geomean_ECS_sim"] for p in pols}
            rk = rank[(rank["p2"] == p2) & (rank["variant"] == variant)]
            blk[f"ranking_{variant}"] = {
                "by_mean_success_model": sorted(pols, key=lambda p: -ms[p]),
                "by_mean_success_sim": sorted(pols, key=lambda p: -ss[p]),
                "by_geomean_ECS_model": sorted(pols, key=lambda p: me[p]),
                "by_geomean_ECS_sim": sorted(pols, key=lambda p: se[p]),
                "per_cell_success_ranking_identical": rate(rk[rk["metric"] == "success"], "ranking_identical"),
                "per_cell_ECS_ranking_identical": rate(rk[rk["metric"] == "ECS"], "ranking_identical"),
                "per_cell_best_success_policy_identical": rate(rk[rk["metric"] == "success"], "best_set_identical"),
                "per_cell_best_ECS_policy_identical": rate(rk[rk["metric"] == "ECS"], "best_set_identical"),
                "success_pairs_distinct_k": int(rk[rk["metric"] == "success"]["n_pairs_distinct_k"].sum()),
                "success_pairs_agree": int(rk[rk["metric"] == "success"]["n_pairs_agree"].sum()),
                "success_disagreements_above_0.01": int(rk[rk["metric"] == "success"]["n_material_disagreements"].sum()),
                "success_largest_disagreement": _r(rk[rk["metric"] == "success"]["largest_disagreement"].max()),
                "ECS_pairs_distinct_k": int(rk[rk["metric"] == "ECS"]["n_pairs_distinct_k"].sum()),
                "ECS_pairs_agree": int(rk[rk["metric"] == "ECS"]["n_pairs_agree"].sum()),
                "ECS_disagreements_above_1pct": int(rk[rk["metric"] == "ECS"]["n_material_disagreements"].sum()),
                "ECS_largest_relative_disagreement": _r(rk[rk["metric"] == "ECS"]["largest_disagreement"].max()),
            }
        pol_summary[p2_label(p2)] = blk

    reps = representative_cells(rows)
    summary = {
        "script": "analysis/noisy_circuit_validation.py",
        "description": ("Exact density-matrix simulation (Qiskit Aer) of complete compiled-bitmap (model B) Grover "
                        "circuits under gate-level depolarising noise and readout error, compared with the "
                        "specification's global-depolarising-per-iteration model."),
        "settings": {
            "quick": args.quick, "subset": args.subset if not args.quick else "quick",
            "cells_rule": ("N in {8,16}, seed 11 (N = 16 only K = 1)" if args.quick else
                           {"stratified": "N in {8,16}, seeds {11,33}; N = 32 seed 11",
                            "full": "N in {8,16}, all seeds; N = 32 seed 11",
                            "budget": ("N = 8 all seeds; N = 16 all seeds for K <= 3, seeds {11,33} for K = 4, "
                                       "seed 11 for K = 5; N = 32 seed 11 for K <= 3 (circuits with at most "
                                       "8 qubits at N = 32; 9-10-qubit N = 32 circuits excluded for run time)")}[args.subset]),
            "k_range": "0 .. max(k_opt + 1, k_std + 1) at the true M",
            "transpile": {"basis": ["cx", "rz", "sx", "x"], "optimization_level": 2, "seed_transpiler": 11,
                          "coupling_map": None},
            "p2_levels": list(P2_LEVELS), "p1_over_p2": P1_RATIO, "pro": PRO, "alpha": ALPHA,
            "noise_channels": ("depolarizing_error(p1, 1) after every rz, sx and x; depolarizing_error(p2, 2) after "
                               "every cx (Aer convention: with probability p the gate's qubits are replaced by the "
                               "maximally mixed state); no idle noise"),
            "readout": ("symmetric bit flip with probability pro on each index qubit, applied exactly to the "
                        "density-matrix index distribution"),
            "simulator": "AerSimulator(method='density_matrix'), save_probabilities on the index register, 1 thread",
            "model": ("P = (1-pro)^n [lambda^k P_k + (1-lambda^k) M/N] + (1-(1-pro)^n) M/N, lambda^k = "
                      "(1-p2)^(CX(k)-CX(0)) (1-p1)^(oneq(k)-oneq(0)) from the same transpiled circuit"),
            "effective_rate_model": ("diagnostic only: same formula with p2 -> 15/16 p2 and p1 -> 3/4 p1, the "
                                     "probability that Aer's depolarizing channel applies a non-identity Pauli"),
            "ECS": "C_total(k)/P(k), C_total = (oneq(k)-oneq(0)) + 10 (CX(k)-CX(0)) + 2n",
            "bootstrap": {"unit": "(dataset, query) cluster", "B": BOOT_B, "rng": f"numpy default_rng({BOOT_SEED})",
                          "interval": "percentile 95%"},
            "workers": workers, "threads_per_worker": 1,
        },
        "environment": {"python": sys.version.split()[0], "qiskit": ver("qiskit"), "qiskit_aer": ver("qiskit-aer"),
                        "numpy": np.__version__, "pandas": pd.__version__},
        "runtime_seconds": {"total_wall": round(time.time() - t_start, 1), "simulation_wall": round(t_sim, 1),
                            "summed_per_circuit_this_run": round(cpu_seconds, 1),
                            "circuits_reused_from_resume": n_reused,
                            "summed_per_circuit_all": round(sum(r["t_transpile"] + r["t_statevector"]
                                                                + sum(r["t_density"].values())
                                                                for r in per_unit), 1)},
        "counts": {"cells": n_cells_done, "cells_selected": len(cells), "circuits": int(len(per_unit)),
                   "rows_cell_k_p2": int(len(rows)), "rows_k_ge_1": int(len(one)),
                   "cells_by_N": {str(k): int(v) for k, v in cells_df["N"].value_counts().sort_index().items()},
                   "max_qubits": int(rows["qubits"].max()), "max_cx_in_one_circuit": int(rows["cx"].max())},
        "cell_costs_check": {**cc_info, "compiled_counts_match": cc_match},
        "checks": {
            "noiseless_statevector_max_abs_dev_from_sin2": float(sv_dev),
            "noiseless_max_flag_leak": float(rows["flag_leak"].max()),
            "k0_max_abs_sim_minus_M_over_N": float((k0["P_sim"] - k0["M_over_N"]).abs().max()) if len(k0) else None,
            "per_iteration_counts_circuit_over_table": {
                "cx": {"mean": _r(rcx_all.mean(), 5), "min": _r(rcx_all.min(), 5), "max": _r(rcx_all.max(), 5)},
                "oneq": {"mean": _r(roq_all.mean(), 5), "min": _r(roq_all.min(), 5), "max": _r(roq_all.max(), 5)},
                "k1_cx": {"mean": _r(ratio_cx.mean(), 5), "min": _r(ratio_cx.min(), 5), "max": _r(ratio_cx.max(), 5)},
                "k1_oneq": {"mean": _r(ratio_oq.mean(), 5), "min": _r(ratio_oq.min(), 5), "max": _r(ratio_oq.max(), 5)},
            },
            "sampled_cross_check": check_res,
        },
        "accuracy_by_p2_and_N": acc,
        "best_k": bk,
        "policies": pol_summary,
        "representative_cells": [f"{a}|{b}|seed{c}|N{d}" for a, b, c, d in reps],
        "figure": [str(Path(p).name) for p in fig_paths],
        "outputs": sorted({p.name for p in out_dir.glob(f"{PREFIX}*")} | {f"{PREFIX}summary.json"}),
    }
    with open(out_dir / f"{PREFIX}summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log(f"wrote {PREFIX}summary.json and tables for {n_cells_done} cells; total {time.time() - t_start:.0f}s")
    if _LOG["fh"] is not None:
        _LOG["fh"].close()


if __name__ == "__main__":
    main()
