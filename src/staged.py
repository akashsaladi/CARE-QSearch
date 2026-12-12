"""Staged (nested) amplitude amplification over the predicates of a conjunction.

A plan is an ordered partition (P_1, ..., P_m) of the K predicates of a
conjunctive query.  S_i is the set of records that satisfy every predicate in
P_1 u ... u P_i, and S_0 is the whole table of N records.  With A_0 = H^{(x)n},

    A_i = Q_i^{k_i} A_{i-1},      Q_i = -A_{i-1} R_0 A_{i-1}^dagger O_i,

where O_i flips the phase of S_i (a full-prefix oracle: it computes the flags of
every predicate in P_1..P_i, marks their conjunction and uncomputes) and
R_0 = I - 2|0..0><0..0|.  Stage i is amplitude amplification of A_{i-1} with S_i
as the good set (Brassard, Hoyer, Mosca and Tapp), so with |S_0| = N

    sin^2 theta_1 = |S_1| / N,
    sin^2 theta_i = sin^2((2 k_{i-1} + 1) theta_{i-1}) * |S_i| / |S_{i-1}|   (i >= 2),
    P_success     = sin^2((2 k_m + 1) theta_m).

The recursion holds because S_i is a subset of S_{i-1} and the state A_{i-1}|0>
is uniform on S_{i-1}.  The oracle must test the whole prefix: after stage i-1
the records outside S_{i-1} keep a non-zero amplitude, so an oracle that tests
P_i alone would also mark records that fail an earlier predicate.  This is
nested quantum search (Cerf, Grover and Williams 2000) and a two-level case of
variable-time amplitude amplification (Ambainis 2010, 2012); for m = 1 it is
Grover search.

Costs are compositional over separately compiled blocks (model B: compiled
bitmap blocks; model A: comparators on loaded attribute registers):

    C(A_0) = n,   C(A_i) = (2 k_i + 1) C(A_{i-1}) + k_i (C(O_i) + C(R_0)),
    C_total = C(A_m) + n  (n measurements),

with C = n1q + 10 CX.  The same recursion gives the CX count, the one-qubit
count, a serial depth and the number of R_0 applications.  For m = 1 it gives
k (C(O) + C(R_0) + 2n) + 2n, while the single-stage formula k (C(O) + C_diff) + 2n
counts H R_0 H as one compiled diffusion block.  Every R_0 in A_m sits between two
Hadamard layers (number of layers = 2 x number of R_0 + 1), so for every plan the
two conventions differ by (number of R_0) x (C_diff - C(R_0) - 2n) one-qubit gates;
CX counts agree.  Global depolarising noise is applied once per application of
each Q_i with a survival probability taken from the compiled gate counts of that
application (nested A_{i-1} and its inverse included).

Exact checks: ``simulate_reflections`` and ``simulate_explicit`` evolve
N-dimensional state vectors (the oracles are diagonal), and ``staged_circuit``
builds the actual Qiskit circuit from the shared bitmap blocks.
"""
from __future__ import annotations

import itertools
import math
from typing import Iterable, Sequence

import numpy as np

ALPHA = 10.0  # weight of a CX gate relative to a one-qubit gate


# --------------------------------------------------------------------------
# plans
# --------------------------------------------------------------------------

def kmax_for(N: int) -> int:
    """Largest iteration count searched per stage: ceil(pi/4 sqrt(N)) + 1."""
    return int(math.ceil(math.pi / 4.0 * math.sqrt(N))) + 1


def ordered_partitions(K: int, max_blocks: int = 3) -> list[tuple[tuple[int, ...], ...]]:
    """All ordered partitions of range(K) into 1..max_blocks non-empty blocks.

    Plans are listed by number of blocks, so the single-stage plan comes first.
    K = 5 gives 1 + 30 + 150 = 181 plans.
    """
    plans: list[tuple[tuple[int, ...], ...]] = []
    for m in range(1, min(K, max_blocks) + 1):
        for labels in itertools.product(range(m), repeat=K):
            if len(set(labels)) != m:
                continue
            plans.append(tuple(tuple(j for j in range(K) if labels[j] == b) for b in range(m)))
    return plans


def block_mask(block: Iterable[int]) -> int:
    out = 0
    for j in block:
        out |= 1 << int(j)
    return out


def prefix_masks(plan: Sequence[Sequence[int]]) -> list[int]:
    """Bit masks of P_1, P_1 u P_2, ..., P_1 u ... u P_m."""
    out, cur = [], 0
    for block in plan:
        cur |= block_mask(block)
        out.append(cur)
    return out


def plan_label(plan: Sequence[Sequence[int]]) -> str:
    """'0|1+2|3+4': blocks separated by '|', predicates (written order) by '+'."""
    return "|".join("+".join(str(j) for j in block) for block in plan)


def mask_members(mask: int) -> list[int]:
    return [j for j in range(mask.bit_length()) if (mask >> j) & 1]


# --------------------------------------------------------------------------
# success probability
# --------------------------------------------------------------------------

def success_formula(N: int, sizes: Sequence[float], ks: Sequence[int]) -> float:
    """Closed-form success of a staged plan; sizes = (|S_1|, ..., |S_m|)."""
    sin2 = min(max(float(sizes[0]) / N, 0.0), 1.0)
    p = math.sin((2 * ks[0] + 1) * math.asin(math.sqrt(sin2))) ** 2
    for i in range(1, len(sizes)):
        sin2 = min(max(p * float(sizes[i]) / float(sizes[i - 1]), 0.0), 1.0)
        p = math.sin((2 * ks[i] + 1) * math.asin(math.sqrt(sin2))) ** 2
    return p


def success_grid(N: int, sizes: Sequence[float], kmax: int) -> np.ndarray:
    """Success for every (k_1, ..., k_m) in {0..kmax}^m; array of shape (kmax+1,)*m."""
    odd = 2.0 * np.arange(kmax + 1) + 1.0
    sin2 = min(max(float(sizes[0]) / N, 0.0), 1.0)
    P = np.sin(odd * math.asin(math.sqrt(sin2))) ** 2
    for i in range(1, len(sizes)):
        ratio = float(sizes[i]) / float(sizes[i - 1])
        theta = np.arcsin(np.sqrt(np.clip(P * ratio, 0.0, 1.0)))
        P = np.sin(theta[..., None] * odd) ** 2
    return P


def single_stage_kopt(N: int, M: float) -> int:
    """k_opt = round(pi/(4 theta) - 1/2), theta = asin(sqrt(M/N)) (Boyer et al.)."""
    theta = math.asin(math.sqrt(min(max(M / N, 0.0), 1.0)))
    if theta <= 0:
        return 0
    return int(round(math.pi / (4.0 * theta) - 0.5))


# --------------------------------------------------------------------------
# cost
# --------------------------------------------------------------------------

class Block:
    """Gate counts of one compiled block (CX, one-qubit gates, depth)."""

    __slots__ = ("cx", "oneq", "depth")

    def __init__(self, cx: float, oneq: float, depth: float):
        self.cx, self.oneq, self.depth = float(cx), float(oneq), float(depth)

    @property
    def weighted(self) -> float:
        return self.oneq + ALPHA * self.cx

    def __add__(self, other: "Block") -> "Block":
        return Block(self.cx + other.cx, self.oneq + other.oneq, self.depth + other.depth)

    def scale(self, f: float) -> "Block":
        return Block(f * self.cx, f * self.oneq, f * self.depth)

    def __repr__(self) -> str:
        return f"Block(cx={self.cx:g}, oneq={self.oneq:g}, depth={self.depth:g})"


def count_grid(n: int, oracles: Sequence[Block], zref: Block, kmax: int) -> dict[str, np.ndarray]:
    """Compositional counts of A_m for every k vector; shape (kmax+1,)*m.

    Returns cx, oneq and serial depth of A_m (A_0 = n Hadamards: cx 0, oneq n,
    depth 1), the number of R_0 applications ``nref``, the number of Hadamard
    layers ``nh`` (copies of A_0 or its inverse), and the totals ``weighted``
    (= oneq + 10 cx + n measurements) and ``depth_total`` (+1 measurement layer).
    Every R_0 sits between two Hadamard layers and nh = 2 nref + 1.
    """
    ks = np.arange(kmax + 1, dtype=float)
    cx = np.array(0.0)
    oneq = np.array(float(n))
    depth = np.array(1.0)
    nref = np.array(0.0)
    nh = np.array(1.0)
    for i, O in enumerate(oracles):
        k = ks.reshape((1,) * i + (kmax + 1,))
        f = 2.0 * k + 1.0
        cx = f * cx[..., None] + k * (O.cx + zref.cx)
        oneq = f * oneq[..., None] + k * (O.oneq + zref.oneq)
        depth = f * depth[..., None] + k * (O.depth + zref.depth)
        nref = f * nref[..., None] + k
        nh = f * nh[..., None]
    return {"cx": cx, "oneq": oneq, "depth": depth, "nref": nref, "nh": nh,
            "weighted": oneq + ALPHA * cx + n, "depth_total": depth + 1.0}


def plan_cost(n: int, oracles: Sequence[Block], zref: Block, ks: Sequence[int]) -> dict[str, float]:
    """Scalar version of :func:`count_grid` for one k vector (direct recursion)."""
    cx, oneq, depth, nref, nh = 0.0, float(n), 1.0, 0, 1
    for O, k in zip(oracles, ks):
        cx = (2 * k + 1) * cx + k * (O.cx + zref.cx)
        oneq = (2 * k + 1) * oneq + k * (O.oneq + zref.oneq)
        depth = (2 * k + 1) * depth + k * (O.depth + zref.depth)
        nref = (2 * k + 1) * nref + k
        nh = (2 * k + 1) * nh
    return {"cx": cx, "oneq": oneq, "depth": depth, "nref": nref, "nh": nh,
            "weighted": oneq + ALPHA * cx + n, "depth_total": depth + 1.0}


# --------------------------------------------------------------------------
# noise (global depolarising, SPEC model)
# --------------------------------------------------------------------------

def log_survival_per_stage(n: int, oracles: Sequence[Block], zref: Block, ks: Sequence[int],
                           p2: float, p1: float | None = None) -> float:
    """log Lambda(A_m), applying the channel once per application of each Q_i.

    lambda_i = (1 - p2)^{CX(Q_i)} (1 - p1)^{oneq(Q_i)} with CX(Q_i) = 2 CX(A_{i-1}) +
    CX(O_i) + CX(R_0) (likewise oneq); Lambda(A_i) = Lambda(A_{i-1}) lambda_i^{k_i},
    Lambda(A_0) = 1 (the initial Hadamard layer is not an iteration, as in the SPEC).
    """
    p1 = p2 / 10.0 if p1 is None else p1
    l2 = math.log1p(-p2) if p2 > 0 else 0.0
    l1 = math.log1p(-p1) if p1 > 0 else 0.0
    cx, oneq, logL = 0.0, float(n), 0.0
    for O, k in zip(oracles, ks):
        q_cx = 2 * cx + O.cx + zref.cx
        q_oneq = 2 * oneq + O.oneq + zref.oneq
        logL += k * (q_cx * l2 + q_oneq * l1)
        cx = cx + k * q_cx
        oneq = oneq + k * q_oneq
    return logL


def log_survival_from_totals(cx_total, oneq_total, n: int, p2: float, p1: float | None = None):
    """Same quantity from the totals of A_m: every gate of A_m except the first H layer."""
    p1 = p2 / 10.0 if p1 is None else p1
    l2 = math.log1p(-p2) if p2 > 0 else 0.0
    l1 = math.log1p(-p1) if p1 > 0 else 0.0
    return np.asarray(cx_total) * l2 + (np.asarray(oneq_total) - n) * l1


def noisy_success(P, log_surv, frac_marked, n: int, readout: float):
    """P_noisy = (1-pro)^n [L P + (1-L) M/N] + (1 - (1-pro)^n) M/N, L = exp(log_surv)."""
    L = np.exp(log_surv)
    ro = (1.0 - readout) ** n
    return ro * (L * P + (1.0 - L) * frac_marked) + (1.0 - ro) * frac_marked


# --------------------------------------------------------------------------
# exact state-vector checks
# --------------------------------------------------------------------------

def hadamard_matrix(n: int) -> np.ndarray:
    H = np.array([[1.0]])
    h = np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0)
    for _ in range(n):
        H = np.kron(H, h)
    return H


def _phase_diag(N: int, good: Iterable[int]) -> np.ndarray:
    d = np.ones(N)
    d[np.fromiter((int(x) for x in good), dtype=int)] = -1.0
    return d


def simulate_reflections(N: int, prefix_sets: Sequence[Iterable[int]], ks: Sequence[int]) -> tuple[float, np.ndarray]:
    """Evolve A_m|0> on an N-vector using A R_0 A^dagger = I - 2|psi><psi|, psi = A|0>.

    Each stage applies (-(I - 2|psi_{i-1}><psi_{i-1}|) O_i)^{k_i} to psi_{i-1};
    O_i is the diagonal phase flip on S_i.  Returns (P(index in S_m), psi_m).
    """
    psi = np.full(N, 1.0 / math.sqrt(N))
    for S, k in zip(prefix_sets, ks):
        d = _phase_diag(N, S)
        ref = psi.copy()
        v = psi.copy()
        for _ in range(int(k)):
            v = d * v
            v = -(v - 2.0 * ref * (ref @ v))
        psi = v
    final = np.fromiter((int(x) for x in prefix_sets[-1]), dtype=int)
    return float(np.sum(psi[final] ** 2)), psi


def simulate_explicit(N: int, prefix_sets: Sequence[Iterable[int]], ks: Sequence[int]) -> tuple[float, float]:
    """Build A_0 = H^{(x)n}, R_0, O_i and every A_i as explicit N x N matrices.

    Q_i = -A_{i-1} R_0 A_{i-1}^T O_i and A_i = Q_i^{k_i} A_{i-1} (all real).  Returns
    (P(index in S_m) from A_m|0>, max |A_m A_m^T - I|).
    """
    n = int(round(math.log2(N)))
    A = hadamard_matrix(n)
    R0 = np.eye(N)
    R0[0, 0] = -1.0
    for S, k in zip(prefix_sets, ks):
        O = _phase_diag(N, S)
        Q = -(A @ R0 @ A.T) * O[None, :]
        A = np.linalg.matrix_power(Q, int(k)) @ A
    psi = A[:, 0]
    final = np.fromiter((int(x) for x in prefix_sets[-1]), dtype=int)
    orth = float(np.max(np.abs(A @ A.T - np.eye(N))))
    return float(np.sum(psi[final] ** 2)), orth


# --------------------------------------------------------------------------
# Qiskit circuits (model B blocks from src.circuits)
# --------------------------------------------------------------------------

def prefix_oracle_circuit(N: int, truths: Sequence[Iterable[int]], members: Sequence[int]):
    """Full-prefix phase oracle O on registers (i: n, f: K).

    One predicate: direct phase block (no flag).  Several: flag blocks in
    written order, multi-controlled Z on their flags, flag blocks reversed.
    """
    from qiskit import QuantumCircuit, QuantumRegister

    from src import circuits as C

    n = int(round(math.log2(N)))
    K = len(truths)
    idx = QuantumRegister(n, "i")
    fl = QuantumRegister(K, "f")
    qc = QuantumCircuit(idx, fl, name="prefix_oracle")
    members = list(members)
    if len(members) == 1:
        C.bitmap_phase_block(qc, idx, truths[members[0]], N)
        return qc
    for j in members:
        C.bitmap_flag_block(qc, idx, fl[j], truths[j], N)
    C._mark_flags(qc, [fl[j] for j in members])
    for j in reversed(members):
        C.bitmap_flag_block(qc, idx, fl[j], truths[j], N)
    return qc


def staged_circuit(N: int, truths: Sequence[Iterable[int]], plan: Sequence[Sequence[int]], ks: Sequence[int]):
    """The circuit A_m of a staged plan, built from explicit sub-circuits.

    A_0 = H on the index register; Q_i = O_i, then A_{i-1}^dagger (``inverse()``),
    then R_0 (``src.circuits.zero_reflection``), then A_{i-1}, with a global phase
    of pi for the minus sign.  Index register = qubits 0..n-1, flags after it.
    """
    from qiskit import QuantumCircuit, QuantumRegister

    from src import circuits as C

    n = int(round(math.log2(N)))
    K = len(truths)
    idx = QuantumRegister(n, "i")
    fl = QuantumRegister(K, "f")
    R0 = C.zero_reflection(n, idle=K)
    A = QuantumCircuit(idx, fl, name="A0")
    A.h(idx)
    for i, U in enumerate(prefix_masks(plan)):
        O = prefix_oracle_circuit(N, truths, mask_members(U))
        Q = QuantumCircuit(idx, fl, name=f"Q{i + 1}")
        Q.compose(O, inplace=True)
        Q.compose(A.inverse(), inplace=True)
        Q.compose(R0, inplace=True)
        Q.compose(A, inplace=True)
        Q.global_phase += math.pi
        nxt = A.copy(name=f"A{i + 1}")
        for _ in range(int(ks[i])):
            nxt.compose(Q, inplace=True)
        A = nxt
    return A


def circuit_success(qc, N: int, K: int, final_set: Iterable[int]) -> tuple[float, float]:
    """Statevector of ``qc``: P(flags = 0 and index in final_set), P(any flag set)."""
    from qiskit.quantum_info import Statevector

    probs = np.abs(Statevector(qc).data) ** 2
    probs = probs.reshape(2 ** K, N)  # basis index = idx + N * flags (little-endian)
    final = np.fromiter((int(x) for x in final_set), dtype=int)
    return float(probs[0, final].sum()), float(probs[1:, :].sum())


# --------------------------------------------------------------------------
# first-stage rules
# --------------------------------------------------------------------------

def first_order_scores(prevalences: Sequence[float], single_costs: Sequence[float], full_cost: float,
                       zref_cost: float) -> np.ndarray:
    """(pi/2)(C(O_j) + C(R_0)) + sqrt(s_j)(C(O_full) + C(R_0)) for every predicate j.

    Two-stage plan ({j}, rest) with stage 1 run to full amplitude, small-angle
    limit: staged/single cost ratio = [(pi/2)(C_j + R') + sqrt(s_j)(C_full + R)] /
    (C_full + R') with R = C(R_0) and R' = R + 2n (the Hadamard layers).  The 2n
    term is the same for every j, so it does not change the argmin; it only moves
    the stage / do-not-stage threshold.  The conditional selectivity of the other
    predicates cancels in the ratio, so the rule needs marginal prevalences only.
    """
    s = np.asarray(prevalences, dtype=float)
    c = np.asarray(single_costs, dtype=float)
    return (math.pi / 2.0) * (c + zref_cost) + np.sqrt(s) * (full_cost + zref_cost)


def first_order_ratio(prevalence: float, single_cost: float, full_cost: float, zref_cost: float, n: int) -> float:
    """Predicted staged/single cost ratio of the first-order analysis (with R' = R + 2n)."""
    R, Rp = zref_cost, zref_cost + 2 * n
    return ((math.pi / 2.0) * (single_cost + Rp) + math.sqrt(prevalence) * (full_cost + R)) / (full_cost + Rp)


def argmin_first(values: Sequence[float]) -> int:
    """Index of the smallest value; ties go to the earliest (written order)."""
    v = np.asarray(values, dtype=float)
    return int(np.flatnonzero(v == v.min())[0])


def care_choice(prevalences: Sequence[float], G: Sequence[float], labels: Sequence[str], eps: float = 1e-9) -> int:
    """First predicate of the first-submission CARE order: max -ln(s_j + eps)/(G_j + eps).

    Ties are broken as in src.query_generator.order_conditions(method='care'),
    which sorts by (score, label) in descending order.
    """
    keys = [(-math.log(float(s) + eps) / (float(g) + eps), lab) for s, g, lab in zip(prevalences, G, labels)]
    return max(range(len(keys)), key=lambda j: keys[j])
