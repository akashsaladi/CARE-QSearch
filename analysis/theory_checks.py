#!/usr/bin/env python
"""Numerical checks for the propositions in IEEE ACCESS PAPER/drafts/theory.tex.

Every check is exact (integer schedules, state vectors or density matrices on
small instances, closed-form sums) and reports a maximum error or a number of
violations.  Outputs (all under --out-dir, default analysis/results):

  theory_checks.json        summary of every check
  theory_prop3_cells.csv    per-cell first-stage selection check (Prop. 3)
  theory_prop4_cells.csv    per-cell noisy optimum / ECS check (Prop. 4)
  theory_prop3_asymptotic.csv  exact two-stage cost versus the leading-order formula

Usage: python analysis/theory_checks.py [--quick] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ALPHA = 10.0
SEED = 20261209
BOOT_SEED = 20261208


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def theta_of(M, N):
    return math.asin(math.sqrt(M / N))


def k_opt(theta):
    return int(round(math.pi / (4.0 * theta) - 0.5))


def k_std(M, N):
    return int(math.floor(math.pi / 4.0 * math.sqrt(N / M)))


def cluster_boot(values, clusters, B, rng):
    """Mean of per-cell values with a cluster bootstrap 95% CI (clusters resampled)."""
    values = np.asarray(values, dtype=float)
    labels = sorted(set(clusters))
    idx = {c: i for i, c in enumerate(labels)}
    cid = np.array([idx[c] for c in clusters])
    G = len(labels)
    sums = np.bincount(cid, weights=values, minlength=G)
    cnts = np.bincount(cid, minlength=G).astype(float)
    draws = rng.integers(0, G, size=(B, G))
    w = np.zeros((B, G))
    for b in range(B):
        w[b] = np.bincount(draws[b], minlength=G)
    est = (w @ sums) / (w @ cnts)
    return {"mean": float(sums.sum() / cnts.sum()), "ci95": [float(np.quantile(est, 0.025)),
            float(np.quantile(est, 0.975))], "n_cells": int(cnts.sum()), "n_clusters": G}


# ---------------------------------------------------------------------------
# Proposition 1 and 2: ASAP schedules of abstract gate lists
# ---------------------------------------------------------------------------
# A gate is (support tuple, duration).  ASAP depth = longest weighted path in the
# dependency DAG (gates on a common qubit keep their program order).

def asap(gates, free=None):
    free = defaultdict(int) if free is None else free
    end = 0
    for qs, dur in gates:
        s = max(free[q] for q in qs)
        e = s + dur
        for q in qs:
            free[q] = e
        end = max(end, e)
    return end


def depth(gates):
    return asap(gates)


def rev(block):
    return list(reversed(block))


def W_of(n):
    return tuple(f"i{q}" for q in range(n))


def rand_block(rng, n, j, kind):
    """Random predicate block U_j on index lines W and flag f_j.

    general    : random gates on random subsets of W u {f_j}
    tight_flag : first and last gate act on all of W and on f_j (T1, T2 hold for U and U^dagger)
    tight_W    : first and last gate act on all of W only; the flag is written in between
    """
    W = list(W_of(n))
    f = f"f{j}"
    allq = W + [f]
    g = []
    mid = int(rng.integers(1, 7))
    for _ in range(mid):
        sz = int(rng.integers(1, min(3, len(allq)) + 1))
        qs = tuple(rng.choice(allq, size=sz, replace=False).tolist())
        g.append((qs, int(rng.integers(1, 4))))
    if kind == "general":
        if not any(f in qs for qs, _ in g):
            g.append(((f, W[int(rng.integers(n))]), int(rng.integers(1, 4))))
        return g
    if kind == "tight_flag":
        return [(tuple(allq), int(rng.integers(1, 4)))] + g + [(tuple(allq), int(rng.integers(1, 4)))]
    if kind == "tight_W":
        # every middle gate touches W, so the closing gate on W ends last (T2 for U and U^dagger)
        g = [(qs if any(q in W for q in qs) else qs + (W[int(rng.integers(n))],), dur) for qs, dur in g]
        g.append(((f, W[int(rng.integers(n))]), int(rng.integers(1, 4))))
        return [(tuple(W), int(rng.integers(1, 4)))] + g + [(tuple(W), int(rng.integers(1, 4)))]
    raise ValueError(kind)


def is_tight(block, W):
    """(T1) every gate without a predecessor in the block acts on W;
    (T2) every qubit of W is busy in the last time step of the block's ASAP schedule."""
    free = defaultdict(int)
    seen = set()
    busy_end = {}
    d = depth(block)
    for qs, dur in block:
        if not any(q in seen for q in qs) and not any(q in W for q in qs):
            return False
        s = max(free[q] for q in qs)
        for q in qs:
            free[q] = s + dur
            seen.add(q)
    return all(free[w] == d for w in W)


def ladder(order, tau):
    """K-1 Toffoli rungs: rung 1 on (f_(1), f_(2), a1); rung r on (a_{r-1}, f_(r+1), a_r)."""
    K = len(order)
    rungs = [((f"f{order[0]}", f"f{order[1]}", "a1"), tau)]
    for r in range(2, K):
        rungs.append(((f"a{r-1}", f"f{order[r]}", f"a{r}"), tau))
    return rungs, f"a{K-1}"


def oracle_ladder(blocks, order, tau, dz=1):
    rungs, last = ladder(order, tau)
    compute = [g for j in order for g in blocks[j]] + rungs
    return compute + [((last,), dz)] + rev(compute), compute


def oracle_mcz(blocks, order, n, K, dM, on_index):
    qs = tuple(f"f{j}" for j in range(K)) + (W_of(n) if on_index else ())
    compute = [g for j in order for g in blocks[j]]
    return compute + [(qs, dM)] + rev(compute)


def H_formula(d_ord, tau):
    K = len(d_ord)
    D = np.cumsum(d_ord)
    return max(D[j - 1] + (K - j + 1) * tau for j in range(2, K + 1))


def check_prop1_abstract(rng, n_inst):
    out = {}
    # (a)/(b): serial depth and count for general blocks; how often ASAP depth varies
    max_serial_err = 0
    vary_ladder = vary_mcz_flags = 0
    count_err = 0
    for _ in range(n_inst):
        K = int(rng.integers(2, 6)); n = int(rng.integers(2, 5)); tau = int(rng.choice([1, 6, 12]))
        blocks = [rand_block(rng, n, j, "general") for j in range(K)]
        d = [depth(b) for b in blocks]
        T = [len(b) for b in blocks]
        asap_l, asap_m, counts = set(), set(), set()
        for order in itertools.permutations(range(K)):
            orc, _ = oracle_ladder(blocks, order, tau)
            rungs, _ = ladder(order, tau)
            serial = sum(depth(blocks[j]) for j in order) * 2 + 2 * len(rungs) * tau + 1
            max_serial_err = max(max_serial_err, abs(serial - (2 * sum(d) + 2 * (K - 1) * tau + 1)))
            counts.add(len(orc))
            asap_l.add(depth(orc))
            asap_m.add(depth(oracle_mcz(blocks, order, n, K, 3, on_index=False)))
        count_err = max(count_err, max(abs(c - (2 * sum(T) + 2 * (K - 1) + 1)) for c in counts))
        vary_ladder += len(asap_l) > 1
        vary_mcz_flags += len(asap_m) > 1
    out["general_blocks"] = {"instances": n_inst, "max_abs_err_serial_depth_formula": max_serial_err,
                             "max_abs_err_gate_count_formula": count_err,
                             "frac_instances_asap_depth_varies_ladder": vary_ladder / n_inst,
                             "frac_instances_asap_depth_varies_mcz_on_flags": vary_mcz_flags / n_inst}
    # (c): tight blocks writing the flag in the last layer, ladder: compute-half ASAP = H(pi),
    # full ASAP = 2 H + dz, ascending order minimises H.
    err_H = err_full = asc_viol = 0
    vary = 0
    for _ in range(n_inst):
        K = int(rng.integers(2, 6)); n = int(rng.integers(2, 5)); tau = int(rng.choice([1, 3, 6, 12]))
        blocks = [rand_block(rng, n, j, "tight_flag") for j in range(K)]
        d = [depth(b) for b in blocks]
        Hs = {}
        for order in itertools.permutations(range(K)):
            orc, compute = oracle_ladder(blocks, order, tau)
            Hf = H_formula([d[j] for j in order], tau)
            err_H = max(err_H, abs(depth(compute) - Hf))
            err_full = max(err_full, abs(depth(orc) - (2 * Hf + 1)))
            Hs[order] = depth(compute)
        asc = tuple(sorted(range(K), key=lambda j: d[j]))
        asc_viol += Hs[asc] > min(Hs.values())
        vary += len(set(Hs.values())) > 1
    out["tight_blocks_ladder"] = {"instances": n_inst, "max_abs_err_compute_half_vs_H": int(err_H),
                                  "max_abs_err_full_vs_2H_plus_dz": int(err_full),
                                  "ascending_not_optimal": int(asc_viol),
                                  "frac_instances_depth_varies": vary / n_inst}
    # (d): single marking gate on all flags and all index lines: ASAP = 2 sum d + dM for all orders;
    # the same blocks with the marking gate on the flags only can vary.
    err_d = 0
    vary_flags_only = 0
    not_tight = 0
    for _ in range(n_inst):
        K = int(rng.integers(2, 6)); n = int(rng.integers(2, 5)); dM = int(rng.integers(1, 20))
        kind = "tight_W" if rng.random() < 0.5 else "tight_flag"
        blocks = [rand_block(rng, n, j, kind) for j in range(K)]
        not_tight += not all(is_tight(b, W_of(n)) and is_tight(rev(b), W_of(n)) for b in blocks)
        d = [depth(b) for b in blocks]
        vals = set()
        for order in itertools.permutations(range(K)):
            err_d = max(err_d, abs(depth(oracle_mcz(blocks, order, n, K, dM, True)) - (2 * sum(d) + dM)))
            vals.add(depth(oracle_mcz(blocks, order, n, K, dM, False)))
        vary_flags_only += len(vals) > 1
    out["tight_blocks_single_mark_gate"] = {"instances": n_inst, "instances_failing_T1_T2": int(not_tight),
                                            "max_abs_err_vs_2sum_d_plus_dM_mark_on_index": int(err_d),
                                            "frac_instances_varies_when_mark_on_flags_only": vary_flags_only / n_inst}
    # Table example of the manuscript (c1,c2,c3 with d = 84, 60, 24; tau = 12)
    d_ex = {"c1": 84, "c2": 60, "c3": 24}
    tab = {}
    for order in itertools.permutations(d_ex):
        dd = [d_ex[c] for c in order]
        tab["".join(order)] = {"serial_no_phase": 2 * sum(dd) + 2 * 2 * 12,
                               "asap_shared_tight_no_phase": 2 * int(H_formula(dd, 12)),
                               "parallel_2aK": 2 * int(a_K(dd, 12))}
    out["manuscript_table_example"] = tab
    return out


def a_K(d_ord, tau):
    a = d_ord[0]
    for x in d_ord[1:]:
        a = max(a, x) + tau
    return a


def check_prop2(rng, n_inst):
    err_rec_vs_asap = err_unroll = asc_viol = 0
    exch_viol = 0
    for _ in range(n_inst):
        K = int(rng.integers(2, 8)); tau = int(rng.integers(1, 21))
        d = rng.integers(1, 101, size=K).tolist()
        best = None
        perms = list(itertools.permutations(range(K))) if K <= 6 else [tuple(rng.permutation(K)) for _ in range(400)]
        for order in perms:
            dd = [d[j] for j in order]
            a = a_K(dd, tau)
            unrolled = max([dd[0] + (K - 1) * tau] + [dd[i - 1] + (K - i + 1) * tau for i in range(2, K + 1)])
            err_unroll = max(err_unroll, abs(a - unrolled))
            # parallel model: U_j on its own copy of the index register
            gates = [((f"w{j}", f"f{j}"), d[j]) for j in order]
            rungs, last = ladder(order, tau)
            comp = gates + rungs
            full = comp + [((last,), 1)] + rev(comp)
            err_rec_vs_asap = max(err_rec_vs_asap, abs(depth(comp) - a), abs(depth(full) - (2 * a + 1)))
            best = a if best is None else min(best, a)
            # exchange step: swapping an adjacent inversion never increases a_K
            for i in range(K - 1):
                if dd[i] > dd[i + 1]:
                    sw = dd[:i] + [dd[i + 1], dd[i]] + dd[i + 2:]
                    exch_viol += a_K(sw, tau) > a
        asc = a_K(sorted(d), tau)
        asc_viol += asc > best
    return {"instances": n_inst, "max_abs_err_recursion_vs_asap_schedule": int(err_rec_vs_asap),
            "max_abs_err_unrolled_formula": int(err_unroll), "ascending_not_optimal": int(asc_viol),
            "adjacent_swap_increased_aK": int(exch_viol)}


def check_prop1_qiskit():
    """Concrete compiled counterexample: shared index lines, Toffoli ladder, ASAP depth."""
    from qiskit import QuantumCircuit, QuantumRegister, transpile
    from qiskit.quantum_info import Operator
    from src.circuits import bitmap_flag_block, count_ops

    N, n = 8, 3
    # c0: bit 0 of the index is 1 (one CX); c1: bit 1 is 1 (one CX); c2: a bitmap predicate
    truths = [{i for i in range(N) if i & 1}, {i for i in range(N) if i & 2}, {1, 2, 3, 6, 7}]

    def block(qc, idx, fl, j):
        if j == 0:
            qc.cx(idx[0], fl[0])
        elif j == 1:
            qc.cx(idx[1], fl[1])
        else:
            bitmap_flag_block(qc, idx, fl[2], truths[2], N)

    def build(order, mode):
        idx = QuantumRegister(n, "i"); fl = QuantumRegister(3, "f"); an = QuantumRegister(2, "a")
        qc = QuantumCircuit(idx, fl, an)
        for j in order:
            block(qc, idx, fl, j)
        if mode == "ladder":
            qc.ccx(fl[order[0]], fl[order[1]], an[0]); qc.ccx(an[0], fl[order[2]], an[1])
            qc.z(an[1])
            qc.ccx(an[0], fl[order[2]], an[1]); qc.ccx(fl[order[0]], fl[order[1]], an[0])
        else:
            qc.ccz(fl[order[0]], fl[order[1]], fl[order[2]])
        for j in reversed(order):
            block(qc, idx, fl, j)
        return qc

    marked = truths[0] & truths[1] & truths[2]
    res = {"N": N, "truth_sets": [sorted(t) for t in truths], "marked": sorted(marked), "orders": {}}
    ref = None
    unitary_ok = True
    first_op = {}
    for order in itertools.permutations(range(3)):
        row = {}
        for mode in ("ladder", "ccz_on_flags"):
            qc = build(order, mode)
            t0 = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=0)
            ops = t0.count_ops()
            row[mode] = {"cx_opt0": int(ops.get("cx", 0)),
                         "oneq_opt0": int(sum(v for k, v in ops.items() if k != "cx")),
                         "asap_depth_opt0": int(t0.depth())}
            c2 = count_ops(qc)
            row[mode].update({"cx_opt2": c2["cx"], "oneq_opt2": c2["oneq"], "depth_opt2": c2["depth"]})
            U = Operator(qc)
            if ref is None:
                # ideal: phase flip of marked indices, flags and ancillas |0>
                dim = 2 ** qc.num_qubits
                diag = np.ones(dim, dtype=complex)
                for i in marked:
                    diag[i] = -1  # index register is the low-order qubits
                ref = diag
            M = U.data
            sub = np.array([M[i, i] for i in range(N)])
            off = np.abs(M[:N, :N] - np.diag(sub)).max()
            unitary_ok &= bool(np.allclose(sub, ref[:N]) and off < 1e-9)
            # all orders give the same action on inputs with flags and ancillas in |0>
            # (the only inputs on which the oracle is specified)
            unitary_ok &= bool(np.abs(M[:, :N]).sum(axis=0).max() < 1 + 1e-9)
            if mode not in first_op:
                first_op[mode] = M[:, :N]
            else:
                unitary_ok &= bool(np.allclose(M[:, :N], first_op[mode]))
        res["orders"]["".join(f"c{j}" for j in order)] = row
    res["all_orders_same_operator_and_correct_phase_oracle"] = bool(unitary_ok)
    for mode in ("ladder", "ccz_on_flags"):
        for key in ("cx_opt0", "oneq_opt0", "asap_depth_opt0", "cx_opt2", "oneq_opt2", "depth_opt2"):
            vals = [r[mode][key] for r in res["orders"].values()]
            res[f"{mode}_{key}_range"] = [min(vals), max(vals)]
    return res


# ---------------------------------------------------------------------------
# Proposition 3: staged amplitude amplification
# ---------------------------------------------------------------------------

def hadamard(n):
    H = np.array([[1.0]])
    h = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    for _ in range(n):
        H = np.kron(H, h)
    return H


def staged_tokens(m_stages, ks):
    """Token list of A_m (applied left to right to |0>); tokens: H, O<i>, R, NEG."""
    seq = ["H"]
    for i in range(1, m_stages + 1):
        A = seq
        Adag = list(reversed(A))  # every token is self-inverse
        Q = [f"O{i}"] + Adag + ["R"] + A + ["NEG"]  # Q = -A R0 A^dag O_i (rightmost acts first)
        new = list(A)
        for _ in range(ks[i - 1]):
            new += Q
        seq = new
    return seq


def apply_tokens(seq, N, sets):
    n = int(round(math.log2(N)))
    H = hadamard(n)
    psi = np.zeros(N); psi[0] = 1.0
    diag = {f"O{i+1}": np.where(np.isin(np.arange(N), list(s)), -1.0, 1.0) for i, s in enumerate(sets)}
    R = np.ones(N); R[0] = -1.0
    for t in seq:
        if t == "H":
            psi = H @ psi
        elif t == "R":
            psi = R * psi
        elif t == "NEG":
            psi = -psi
        else:
            psi = diag[t] * psi
    return psi


def staged_formula(N, sizes, ks):
    p_prev, s_prev = 1.0, N
    P = None
    for S, k in zip(sizes, ks):
        st2 = p_prev * S / s_prev
        th = math.asin(math.sqrt(min(1.0, st2)))
        P = math.sin((2 * k + 1) * th) ** 2
        p_prev, s_prev = P, S
    return P


def staged_cost(n, CO, CR, ks):
    """C(A_0) = n; C(A_i) = (2k_i+1) C(A_{i-1}) + k_i (C(O_i) + C_R).  Returns C(A_m)."""
    C = float(n)
    for c, k in zip(CO, ks):
        C = (2 * k + 1) * C + k * (c + CR)
    return C


def check_prop3_exact(rng, n_inst):
    max_err_P = max_err_uniform = 0.0
    max_cost_err = 0
    for _ in range(n_inst):
        n = int(rng.integers(3, 7)); N = 2 ** n
        m = int(rng.integers(1, 4))
        ks = rng.integers(0, 4 if m == 3 else 5, size=m).tolist()
        # nested sets S_1 > S_2 > ... (non-empty)
        cur = list(range(N))
        sets = []
        for _i in range(m):
            sz = int(rng.integers(1, len(cur) + 1))
            cur = sorted(rng.choice(cur, size=sz, replace=False).tolist())
            sets.append(set(cur))
        seq = staged_tokens(m, ks)
        psi = apply_tokens(seq, N, sets)
        Sm = sorted(sets[-1])
        P_sim = float(np.sum(psi[Sm] ** 2))
        P_form = staged_formula(N, [len(s) for s in sets], ks)
        max_err_P = max(max_err_P, abs(P_sim - P_form))
        if P_sim > 1e-9:
            cond = psi[Sm] ** 2 / P_sim
            max_err_uniform = max(max_err_uniform, float(np.abs(cond - 1.0 / len(Sm)).max()))
        # cost recursion versus token count, with random block costs
        CO = rng.integers(1, 1000, size=m).tolist(); CR = int(rng.integers(1, 100))
        cnt = defaultdict(int)
        for t in seq:
            cnt[t] += 1
        token_cost = cnt["H"] * n + cnt["R"] * CR + sum(cnt[f"O{i+1}"] * CO[i] for i in range(m))
        max_cost_err = max(max_cost_err, abs(token_cost - staged_cost(n, CO, CR, ks)))
    return {"instances": n_inst, "max_abs_err_success_formula": max_err_P,
            "max_abs_dev_final_state_from_uniform_on_S_m": max_err_uniform,
            "max_abs_err_cost_recursion_vs_token_count": max_cost_err}


def two_stage_leading(N, M, s1, C1, Cfull, CR, n):
    CD = CR + 2 * n
    return math.pi / 4 * math.sqrt(N / M) * (math.pi / 2 * (C1 + CD) + math.sqrt(s1) * (Cfull + CR))


def m_stage_leading(N, M, fracs, CO, CR, n):
    """(pi/4) sqrt(N/M) [ (pi/2)^{m-1} (C(O_1) + C_D) + sum_{i>=2} (pi/2)^{m-i} sqrt(sigma_{i-1}) (C(O_i)+C_R) ]."""
    m = len(CO)
    CD = CR + 2 * n
    tot = (math.pi / 2) ** (m - 1) * (CO[0] + CD)
    for i in range(2, m + 1):
        tot += (math.pi / 2) ** (m - i) * math.sqrt(fracs[i - 2]) * (CO[i - 1] + CR)
    return math.pi / 4 * math.sqrt(N / M) * tot


def staged_kopt_plan(N, sizes):
    p_prev, s_prev, ks = 1.0, N, []
    for S in sizes:
        th = math.asin(math.sqrt(p_prev * S / s_prev))
        k = k_opt(th)
        ks.append(k)
        p_prev, s_prev = math.sin((2 * k + 1) * th) ** 2, S
    return ks, p_prev


def check_prop3_asymptotic(quick):
    rows = []
    C1, Cfull, CR = 100.0, 1000.0, 50.0
    ps = [12, 16, 20] if quick else [12, 16, 20, 24, 28]
    for p in ps:
        N = 2 ** p; n = p
        for s1 in [0.005, 0.01, 0.05, 0.1, 0.3]:
            for rho in [1e-2, 1e-3, 1e-4]:
                S1 = round(s1 * N); M = round(rho * S1)
                if M < 1:
                    continue
                ks, P = staged_kopt_plan(N, [S1, M])
                exact = staged_cost(n, [C1, Cfull], CR, ks)
                lead = two_stage_leading(N, M, S1 / N, C1, Cfull, CR, n)
                k1 = k_opt(theta_of(M, N))
                single = staged_cost(n, [Cfull], CR, [k1])
                lead1 = math.pi / 4 * math.sqrt(N / M) * (Cfull + CR + 2 * n)
                # three stages: split the second block in two (sigma_2 = sqrt(rho) s1)
                S2 = round(math.sqrt(rho) * S1)
                ks3, P3 = staged_kopt_plan(N, [S1, S2, M]) if S2 > M else (None, None)
                row = {"N": N, "s1": S1 / N, "M_over_S1": M / S1, "k1": ks[0], "k2": ks[1], "P_two_stage": P,
                       "C_two_exact": exact, "C_two_leading": lead, "rel_err_two": exact / lead - 1,
                       "C_single_exact": single, "C_single_leading": lead1, "rel_err_single": single / lead1 - 1}
                if ks3 is not None:
                    CO3 = [C1, (C1 + Cfull) / 2, Cfull]
                    ex3 = staged_cost(n, CO3, CR, ks3)
                    ld3 = m_stage_leading(N, M, [S1 / N, S2 / N], CO3, CR, n)
                    row.update({"C_three_exact": ex3, "C_three_leading": ld3, "rel_err_three": ex3 / ld3 - 1,
                                "P_three_stage": P3})
                rows.append(row)
    return rows


def check_prop3_cells(cells, quick):
    """First-stage selection rule versus exact two-stage ECS optimum on the benchmark cells."""
    """Plans use k_i = k_opt of each stage (the operating point of the proposition);
    the exact criterion is the expected cost per verified hit C_total / P of that plan.
    Cells where every predicate is satisfied by all records of the subset, or where the
    first-stage candidates do not differ, are counted but carry no information."""
    rows = []
    for c in cells:
        if c["K"] < 2 or c["M"] < 1:
            continue
        N, M, n = c["N"], c["M"], c["n"]
        Cfull = c["C_oracle"]; CR = c["C_zref"]; CD = CR + 2 * n
        ko = k_opt(theta_of(M, N))
        P1 = math.sin((2 * ko + 1) * theta_of(M, N)) ** 2
        single = (staged_cost(n, [Cfull], CR, [ko]) + n) / P1
        cand = []
        for j in range(c["K"]):
            t, C1 = c["t"][j], c["C_phase"][j]
            s1 = t / N
            F = math.pi / 2 * (C1 + CD) + math.sqrt(s1) * (Cfull + CR)
            ks, P = staged_kopt_plan(N, [t, M])
            ex = (staged_cost(n, [C1, Cfull], CR, ks) + n) / P if P > 1e-12 else math.inf
            care = -math.log(s1 + 1e-9) / (C1 + 1e-9)
            cand.append((j, F, ex, ks, care))
        best_ex = min(x[2] for x in cand)
        jF = min(cand, key=lambda x: (x[1], x[0]))
        jC = max(cand, key=lambda x: (x[4], -x[0]))
        tol = 1e-9 * best_ex
        informative = int(max(x[2] for x in cand) > best_ex + tol)
        rows.append({
            "dataset": c["dataset"], "query_id": c["query_id"], "seed": c["seed"], "N": N, "M": M, "K": c["K"],
            "low_ratio": int(M / N < 0.25), "informative": informative,
            "k_opt_single": ko, "ECS_single_kopt": single, "ECS_two_best_kopt": best_ex,
            "rule_choice": jF[0], "rule_k": "|".join(map(str, jF[3])), "rule_choice_ECS": jF[2],
            "care_choice": jC[0], "care_choice_ECS": jC[2],
            "rule_matches_exact": int(jF[2] <= best_ex + tol),
            "care_matches_exact": int(jC[2] <= best_ex + tol),
            "rule_regret": jF[2] / best_ex - 1, "care_regret": jC[2] / best_ex - 1,
            "F_rule_min": jF[1], "single_leading_bracket": Cfull + CD,
            "predicted_two_cheaper": int(jF[1] < Cfull + CD),
            "exact_two_cheaper": int(best_ex < single * (1 - 1e-12)),
        })
    return rows


# ---------------------------------------------------------------------------
# Proposition 4: noise and verified repetition
# ---------------------------------------------------------------------------

def check_prop4_channel(rng, n_inst):
    """Density-matrix check of P(k) = lambda^k P_k + (1 - lambda^k) M/N with ancilla flags.

    Global depolarising channels are inserted after each sub-unitary of an iteration
    with random survivals whose product is lambda.
    """
    max_err = 0.0
    for _ in range(n_inst):
        n = int(rng.integers(2, 4)); N = 2 ** n; K = 2
        D = N * 2 ** K
        truths = [set(rng.choice(N, size=int(rng.integers(1, N)), replace=False).tolist()) for _ in range(K)]
        marked = truths[0] & truths[1]
        if not marked:
            continue
        # basis |x, f1, f2> -> index x*4 + f1*2 + f2
        def perm_flag(j):
            P = np.zeros((D, D))
            for x in range(N):
                for f in range(4):
                    bit = (1 << (1 - j))
                    g = f ^ bit if x in truths[j] else f
                    P[x * 4 + g, x * 4 + f] = 1
            return P
        U1, U2 = perm_flag(0), perm_flag(1)
        Z = np.diag([(-1.0 if (i % 4) == 3 else 1.0) for i in range(D)])
        H = hadamard(n)
        Dif = 2 * np.full((N, N), 1.0 / N) - np.eye(N)
        Dfull = np.kron(Dif, np.eye(4))
        parts = [U1, U2, Z, U2, U1, Dfull]
        lam = float(rng.uniform(0.3, 1.0))
        w = rng.dirichlet(np.ones(len(parts)))
        lam_parts = lam ** w
        psi0 = np.kron(H @ np.eye(N)[:, 0], np.eye(4)[:, 0])
        rho = np.outer(psi0, psi0)
        I = np.eye(D) / D
        M = len(marked)
        th = theta_of(M, N)
        for k in range(0, 9):
            if k > 0:
                for U, l in zip(parts, lam_parts):
                    rho = l * (U @ rho @ U.T) + (1 - l) * I
            probs = np.real(np.diag(rho)).reshape(N, 4).sum(axis=1)
            P_sim = probs[sorted(marked)].sum()
            P_form = lam ** k * math.sin((2 * k + 1) * th) ** 2 + (1 - lam ** k) * M / N
            max_err = max(max_err, abs(P_sim - P_form))
    return {"instances": n_inst, "max_abs_err_density_matrix_vs_formula": max_err}


def prop4_analyse(N, M, lam, r, a, c):
    """Noisy optimum and ECS minimiser for P(k) = q + r lam^k (P_k - q), C(k) = k a + c."""
    q = M / N
    th = theta_of(M, N)
    ko = k_opt(th)
    K1 = int(math.floor(math.pi / (2 * th) - 0.5))

    def P(k):
        k = np.asarray(k, dtype=float)
        return q + r * lam ** k * (np.sin((2 * k + 1) * th) ** 2 - q)

    def C(k):
        return np.asarray(k, dtype=float) * a + c

    kf = np.arange(K1 + 1)
    Pf = P(kf)
    k_lam1 = int(np.argmax(np.round(Pf, 15)))
    k_ecs1 = int(np.argmin(np.round(C(kf) / Pf, 9)))
    res = {"N": N, "M": M, "lam": lam, "r": r, "a": a, "c": c, "k_opt": ko, "K1": K1,
           "k_lam_first_lobe": k_lam1, "k_ecs_first_lobe": k_ecs1}
    if lam < 1 and q < 0.5:
        bound = ko + math.log((1 - q) / (1 - 2 * q)) / math.log(1 / lam)
        kmax = int(math.floor(bound)) + 2 * K1 + 5
        vals = P(np.arange(kmax + 1))
        res.update({"bound_global": bound, "k_lam_global": int(np.argmax(np.round(vals, 15))),
                    "cond_global_in_first_lobe": bool(bound - ko < K1 + 1 - ko)})
    Pko = float(P(ko))
    e_ref = float(C(max(ko, 1))) / float(P(max(ko, 1)))
    kmax_e = max(int(math.ceil((e_ref - c) / a)) + 1, max(ko, 1))
    ks = np.arange(kmax_e + 1)
    Pk = P(ks)
    ev = np.where(Pk > 0, C(ks) / np.maximum(Pk, 1e-300), np.inf)
    ev_r = np.round(ev, 9)
    res["k_ecs_global"] = int(np.argmin(ev_r))
    res["k_ecs_global_k_ge_1"] = int(1 + np.argmin(ev_r[1:])) if len(ev_r) > 1 else 1
    res["ecs_condition"] = bool(Pko >= float(C(ko)) / float(C(K1 + 1)))
    res["sampling_condition"] = bool(c / q <= a + c)
    return res


def check_prop4_grid(rng, n_inst):
    viol = defaultdict(int)
    n_glob = n_cond = n_glob_out = n_ecs_cond = n_ecs_out = n_ecs_out_cond = 0
    example = None
    for _ in range(n_inst):
        N = int(2 ** rng.integers(3, 13))
        M = int(rng.integers(1, max(2, N // 2)))
        lam = float(1 - 10 ** rng.uniform(-6, -0.3)) if rng.random() < 0.95 else 1.0
        r = float(rng.choice([1.0, 0.98, 0.9]))
        a = float(10 ** rng.uniform(1, 4)); c = 2.0 * math.log2(N)
        res = prop4_analyse(N, M, lam, r, a, c)
        viol["first_lobe_argmax_P_gt_kopt"] += res["k_lam_first_lobe"] > res["k_opt"]
        viol["first_lobe_argmin_ECS_gt_first_lobe_argmax_P"] += res["k_ecs_first_lobe"] > res["k_lam_first_lobe"]
        if "k_lam_global" in res:
            n_glob += 1
            viol["global_argmax_exceeds_bound"] += res["k_lam_global"] > res["bound_global"] + 1e-9
            if res["k_lam_global"] > res["k_opt"]:
                n_glob_out += 1
                if example is None or res["lam"] < example["lam"]:
                    example = res
            if res["cond_global_in_first_lobe"]:
                n_cond += 1
                viol["global_argmax_gt_kopt_under_condition"] += res["k_lam_global"] > res["k_opt"]
        if res["sampling_condition"]:
            viol["sampling_condition_but_k_ecs_not_0"] += res["k_ecs_global"] != 0
        viol["k_ecs_ge1_gt_kopt_under_condition"] += res["ecs_condition"] and res["k_ecs_global_k_ge_1"] > max(res["k_opt"], 1)
        if res["ecs_condition"]:
            n_ecs_cond += 1
            viol["global_argmin_ECS_gt_kopt_under_condition"] += res["k_ecs_global"] > res["k_opt"]
        else:
            n_ecs_out_cond += res["k_ecs_global"] > res["k_opt"]
        n_ecs_out += res["k_ecs_global"] > res["k_opt"]
    return {"instances": n_inst, "violations": dict(viol) | {k: 0 for k in [
                "first_lobe_argmax_P_gt_kopt", "first_lobe_argmin_ECS_gt_first_lobe_argmax_P",
                "global_argmax_exceeds_bound", "global_argmax_gt_kopt_under_condition",
                "global_argmin_ECS_gt_kopt_under_condition", "sampling_condition_but_k_ecs_not_0",
                "k_ecs_ge1_gt_kopt_under_condition"] if k not in viol},
            "instances_with_global_P_check": n_glob,
            "frac_global_argmax_P_gt_kopt": n_glob_out / max(1, n_glob),
            "frac_condition_first_lobe_holds": n_cond / max(1, n_glob),
            "frac_ecs_condition_holds": n_ecs_cond / n_inst,
            "frac_global_argmin_ECS_gt_kopt": n_ecs_out / n_inst,
            "example_global_argmax_beyond_first_lobe": example}


NOISE_LEVELS = {"low": (1e-5, 0.005), "medium": (1e-4, 0.01), "high": (1e-3, 0.02)}


def check_prop4_cells(cells):
    rows = []
    for c in cells:
        if c["M"] < 1 or c["M"] >= c["N"]:
            continue
        N, M, n = c["N"], c["M"], c["n"]
        cx_it = c["B_oracle_cx"] + c["B_diff_cx"]; oq_it = c["B_oracle_oneq"] + c["B_diff_oneq"]
        a = oq_it + ALPHA * cx_it
        for lvl, (p2, pro) in NOISE_LEVELS.items():
            lam = (1 - p2) ** cx_it * (1 - p2 / 10) ** oq_it
            r = (1 - pro) ** n
            res = prop4_analyse(N, M, lam, r, a, 2.0 * n)
            rows.append({"dataset": c["dataset"], "query_id": c["query_id"], "seed": c["seed"], "N": N, "M": M,
                         "level": lvl, "lam": lam, "k_opt": res["k_opt"],
                         "k_lam_first_lobe": res["k_lam_first_lobe"], "k_lam_global": res.get("k_lam_global"),
                         "k_ecs_global": res["k_ecs_global"], "ecs_condition": int(res["ecs_condition"]),
                         "ecs_le_kopt": int(res["k_ecs_global"] <= res["k_opt"]),
                         "kopt_minus_kecs": res["k_opt"] - res["k_ecs_global"],
                         "k_ecs_k_ge_1": res["k_ecs_global_k_ge_1"],
                         "ecs_ge1_le_kopt": int(res["k_ecs_global_k_ge_1"] <= max(res["k_opt"], 1)),
                         "kopt_minus_kecs_ge1": max(res["k_opt"], 1) - res["k_ecs_global_k_ge_1"],
                         "k_ecs_is_0": int(res["k_ecs_global"] == 0),
                         "sampling_condition": int(res["sampling_condition"]),
                         "global_argmax_beyond_first_lobe": int((res.get("k_lam_global") or 0) > res["K1"])})
    return rows


# ---------------------------------------------------------------------------
# Remark: fixed-point search and quantum counting
# ---------------------------------------------------------------------------

def cheb_T(L, x):
    if abs(x) <= 1:
        return math.cos(L * math.acos(x))
    return math.copysign(1, x) ** L * math.cosh(L * math.acosh(abs(x)))


def ylc_success_sim(lam_frac, l, delta):
    """Yoder-Low-Chuang fixed-point sequence in the 2-d (target, non-target) subspace."""
    L = 2 * l + 1
    gamma = 1.0 / cheb_T(1.0 / L, 1.0 / delta)
    alphas = [2 * math.atan2(1.0, math.tan(2 * math.pi * j / L) * math.sqrt(1 - gamma ** 2)) for j in range(1, l + 1)]
    betas = [-alphas[l - j] for j in range(1, l + 1)]  # beta_j = -alpha_{l-j+1}
    s = np.array([math.sqrt(lam_frac), math.sqrt(1 - lam_frac)], dtype=complex)
    psi = s.copy()
    Ps = np.outer(s, s.conj())
    for a, b in zip(alphas, betas):
        St = np.diag([np.exp(1j * b), 1.0])
        Ss = np.eye(2) - (1 - np.exp(-1j * a)) * Ps
        psi = -Ss @ St @ psi
    return float(abs(psi[0]) ** 2)


def ylc_success_formula(lam_frac, L, delta):
    g_inv = cheb_T(1.0 / L, 1.0 / delta)
    return 1 - delta ** 2 * cheb_T(L, g_inv * math.sqrt(1 - lam_frac)) ** 2


def check_fixed_point(quick):
    max_err = 0.0
    min_margin = math.inf
    cases = 0
    for delta in [0.1, math.sqrt(0.05), math.sqrt(0.1), 0.5]:
        for w in [1 / 256, 1 / 64, 1 / 16, 0.1]:
            L = int(math.ceil(math.log(2 / delta) / math.sqrt(w)))
            if L % 2 == 0:
                L += 1
            l = (L - 1) // 2
            for lam_frac in np.linspace(w, 1.0, 25 if quick else 120):
                sim = ylc_success_sim(float(lam_frac), l, delta)
                form = ylc_success_formula(float(lam_frac), L, delta)
                max_err = max(max_err, abs(sim - form))
                min_margin = min(min_margin, sim - (1 - delta ** 2))
                cases += 1
    # cost ratio to Grover with known M at w = M/N
    ratio = {f"delta2={d2}": 2 / math.pi * math.log(2 / math.sqrt(d2)) for d2 in (0.01, 0.05, 0.1)}
    return {"cases": cases, "max_abs_err_sim_vs_closed_form": max_err,
            "min_success_minus_(1-delta^2)_over_lambda>=w": min_margin,
            "leading_cost_ratio_fixed_point_over_grover_at_w_eq_M_over_N": ratio}


def counting_distribution(N, M, t):
    """Exact phase-estimation distribution for quantum counting (explicit G^x |s>, then DFT)."""
    n = int(round(math.log2(N)))
    H = hadamard(n)
    s = H[:, 0]
    marked = np.zeros(N); marked[:M] = 1
    O = np.diag(1 - 2 * marked)
    G = (2 * np.outer(s, s) - np.eye(N)) @ O
    P = 2 ** t
    V = np.zeros((P, N))
    v = s.copy()
    for x in range(P):
        V[x] = v
        v = G @ v
    F = np.fft.fft(V, axis=0) / P  # amplitude of outcome y: (1/P) sum_x e^{-2 pi i x y/P} G^x s
    return (np.abs(F) ** 2).sum(axis=1)


def check_counting(quick):
    worst = math.inf
    max_norm_err = 0.0
    cases = []
    for N in ([16, 64] if quick else [16, 64, 256]):
        for M in sorted({1, 2, max(1, N // 16), N // 4, N // 2 - 1}):
            for t in ([4, 6] if quick else [4, 5, 6, 7, 8]):
                p = counting_distribution(N, M, t)
                P = 2 ** t
                max_norm_err = max(max_norm_err, abs(p.sum() - 1))
                Mt = N * np.sin(np.pi * np.arange(P) / P) ** 2
                bound = 2 * math.pi * math.sqrt(M * (N - M)) / P + math.pi ** 2 * N / P ** 2
                prob_ok = float(p[np.abs(Mt - M) <= bound + 1e-9].sum())
                worst = min(worst, prob_ok)
                cases.append({"N": N, "M": M, "t": t, "prob_within_bound": prob_ok})
    # evaluations needed for relative error eps (quadratic in P)
    def P_eps(N, M, eps):
        return math.pi / (eps * M) * (math.sqrt(M * (N - M)) + math.sqrt(M * (N - M) + eps * M * N))
    examples = {f"N={N},M={M},eps={e}": {"P_eps": P_eps(N, M, e),
                                         "grover_k_std": k_std(M, N),
                                         "ratio_P_eps_over_(pi/4)sqrt(N/M)": P_eps(N, M, e) / (math.pi / 4 * math.sqrt(N / M))}
                for (N, M) in [(256, 4), (256, 16), (4096, 16)] for e in (0.25, 0.5)}
    return {"cases": len(cases), "min_prob_within_BHT_bound": worst, "BHT_guarantee": 8 / math.pi ** 2,
            "max_abs_err_distribution_normalisation": max_norm_err, "P_eps_examples": examples}


# ---------------------------------------------------------------------------
# cell data
# ---------------------------------------------------------------------------

def load_cells(path):
    import pandas as pd
    df = pd.read_csv(path)
    cells = []
    for _, r in df.iterrows():
        w = lambda cx, oq: float(oq) + ALPHA * float(cx)
        pcx = [float(x) for x in str(r["B_phase_cx"]).split("|")]
        poq = [float(x) for x in str(r["B_phase_oneq"]).split("|")]
        cells.append({
            "dataset": r["dataset"], "query_id": r["query_id"], "seed": int(r["seed"]), "K": int(r["K"]),
            "N": int(r["N"]), "M": int(r["M"]), "n": int(r["n"]),
            "t": [int(x) for x in str(r["true_counts"]).split("|")],
            "C_phase": [w(a, b) for a, b in zip(pcx, poq)],
            "C_oracle": w(r["B_oracle_cx"], r["B_oracle_oneq"]), "C_zref": w(r["B_zref_cx"], r["B_zref_oneq"]),
            "B_oracle_cx": float(r["B_oracle_cx"]), "B_oracle_oneq": float(r["B_oracle_oneq"]),
            "B_diff_cx": float(r["B_diff_cx"]), "B_diff_oneq": float(r["B_diff_oneq"]),
        })
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="fewer random instances")
    ap.add_argument("--out-dir", default=str(ROOT / "analysis" / "results"))
    ap.add_argument("--cells", default=str(ROOT / "analysis" / "results" / "cell_costs.csv"),
                    help="cell cost table written by analysis/cell_costs.py (read only)")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    q = args.quick
    B = 1000 if q else 10000
    t0 = time.time()
    res = {"seed": SEED, "quick": q}

    res["prop1_abstract"] = check_prop1_abstract(rng, 60 if q else 400)
    print("prop1 abstract done", flush=True)
    res["prop1_qiskit_counterexample"] = check_prop1_qiskit()
    print("prop1 qiskit done", flush=True)
    res["prop2"] = check_prop2(rng, 100 if q else 1000)
    print("prop2 done", flush=True)
    res["prop3_exact"] = check_prop3_exact(rng, 60 if q else 400)
    asym = check_prop3_asymptotic(q)
    import pandas as pd
    adf = pd.DataFrame(asym)
    adf.to_csv(out / "theory_prop3_asymptotic.csv", index=False)
    sel = adf[(adf.N >= 2 ** 16) & (adf.s1 <= 0.05) & (adf.M_over_S1 <= 1e-3)]
    res["prop3_asymptotic"] = {
        "rows": len(adf),
        "max_abs_rel_err_two_stage_all": float(adf.rel_err_two.abs().max()),
        "max_abs_rel_err_two_stage_N>=2^16_s1<=0.05_ratio<=1e-3": float(sel.rel_err_two.abs().max()) if len(sel) else None,
        "max_abs_rel_err_single_stage_all": float(adf.rel_err_single.abs().max()),
        "max_abs_rel_err_three_stage_N>=2^16_s1<=0.05_ratio<=1e-3":
            float(sel.rel_err_three.abs().max()) if len(sel) and "rel_err_three" in sel else None,
        "min_two_stage_success": float(adf.P_two_stage.min()),
    }
    print("prop3 synthetic done", flush=True)

    cells_path = Path(args.cells)
    if cells_path.exists():
        cells = load_cells(cells_path)
        if q:
            cells = [c for c in cells if c["N"] <= 64]
        res["cells_source"] = str(cells_path)
        res["cells_used"] = len(cells)
        res["cells_excluded_M0"] = sum(1 for c in cells if c["M"] < 1)
        brng = np.random.default_rng(BOOT_SEED)
        p3 = pd.DataFrame(check_prop3_cells(cells, q))
        p3.to_csv(out / "theory_prop3_cells.csv", index=False)
        summ = {"cells_K>=2": int(len(p3)), "informative_cells": int(p3.informative.sum())}
        for name, sub in [("all_K>=2", p3), ("informative", p3[p3.informative == 1]),
                          ("informative_M/N<1/4", p3[(p3.informative == 1) & (p3.low_ratio == 1)])]:
            if len(sub) == 0:
                continue
            cl = list(zip(sub.dataset, sub.query_id))
            summ[name] = {
                "rule_matches_exact_best_first_predicate": cluster_boot(sub.rule_matches_exact, cl, B, brng),
                "care_score_matches_exact_best_first_predicate": cluster_boot(sub.care_matches_exact, cl, B, brng),
                "rule_regret_mean": cluster_boot(sub.rule_regret, cl, B, brng),
                "care_regret_mean": cluster_boot(sub.care_regret, cl, B, brng),
                "exact_two_stage_cheaper": cluster_boot(sub.exact_two_cheaper, cl, B, brng),
                "predicted_two_stage_cheaper": cluster_boot(sub.predicted_two_cheaper, cl, B, brng),
                "condition_agrees_with_exact": cluster_boot((sub.exact_two_cheaper == sub.predicted_two_cheaper).astype(float), cl, B, brng),
            }
        res["prop3_cells"] = summ
        print("prop3 cells done", flush=True)
        p4 = pd.DataFrame(check_prop4_cells(cells))
        p4.to_csv(out / "theory_prop4_cells.csv", index=False)
        s4 = {}
        for lvl in NOISE_LEVELS:
            sub = p4[p4.level == lvl]
            cl = list(zip(sub.dataset, sub.query_id))
            s4[lvl] = {"cells": len(sub),
                       "lambda_median": float(sub.lam.median()),
                       "first_lobe_argmax_P_gt_kopt": int((sub.k_lam_first_lobe > sub.k_opt).sum()),
                       "global_argmax_P_gt_kopt": int((sub.k_lam_global.fillna(-1) > sub.k_opt).sum()),
                       "ecs_condition_holds": int(sub.ecs_condition.sum()),
                       "ecs_gt_kopt_under_condition": int(((sub.ecs_condition == 1) & (sub.ecs_le_kopt == 0)).sum()),
                       "share_ecs_le_kopt": cluster_boot(sub.ecs_le_kopt, cl, B, brng),
                       "mean_kopt_minus_kecs": cluster_boot(sub.kopt_minus_kecs, cl, B, brng),
                       "share_k_ecs_is_0_random_sampling": cluster_boot(sub.k_ecs_is_0, cl, B, brng),
                       "share_sampling_condition_holds": cluster_boot(sub.sampling_condition, cl, B, brng),
                       "share_ecs_k_ge_1_le_kopt": cluster_boot(sub.ecs_ge1_le_kopt, cl, B, brng),
                       "mean_kopt_minus_kecs_k_ge_1": cluster_boot(sub.kopt_minus_kecs_ge1, cl, B, brng),
                       "global_argmax_P_beyond_first_lobe": int(sub.global_argmax_beyond_first_lobe.sum())}
        res["prop4_cells"] = s4
        print("prop4 cells done", flush=True)
    else:
        res["cells_source"] = None
        res["note"] = f"{cells_path} not found; cell-level checks skipped"

    res["prop4_channel"] = check_prop4_channel(rng, 20 if q else 120)
    res["prop4_grid"] = check_prop4_grid(rng, 2000 if q else 20000)
    print("prop4 done", flush=True)
    res["remark_fixed_point"] = check_fixed_point(q)
    res["remark_counting"] = check_counting(q)
    res["runtime_s"] = round(time.time() - t0, 1)
    with open(out / "theory_checks.json", "w") as fh:
        json.dump(res, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(res, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
