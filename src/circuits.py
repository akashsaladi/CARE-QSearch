"""Compiled Qiskit circuits for conjunctive predicate oracles.

Two oracle models are built here, both from explicit reversible circuits:

* Attribute-access model (model A).  Each predicate is a reversible comparator
  (threshold) or a multi-controlled X (equality) acting on a b-bit register that
  holds the record's attribute value.  Loading that value (a QRAM call) is not
  counted; this is the usual oracle-model convention.
* Compiled-bitmap model (model B).  The truth value of each predicate on each of
  the N records is compiled into the circuit as a one-bit lookup table (a bitmap
  index over the records), so the data-loading cost is included and grows with N.

In both models a single-stage phase oracle computes one flag per predicate,
marks the conjunction with a multi-controlled Z on the flags and uncomputes the
flags in reverse order.  Gate counts are taken from Qiskit's transpiler.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Iterable, Sequence

from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import IntegerComparatorGate

BASIS_GATES = ["cx", "rz", "sx", "x"]
OPT_LEVEL = 2
TRANSPILE_SEED = 11

# Bit width of each attribute register in model A (values are stored as
# non-negative integers; oldpeak is stored in tenths).
ATTRIBUTE_BITS = {
    "age": 7, "sex": 1, "cp": 3, "trestbps": 8, "chol": 10, "fbs": 1, "restecg": 2,
    "thalach": 8, "exang": 1, "oldpeak": 6, "slope": 2, "ca": 2, "thal": 3,
}
ATTRIBUTE_SCALE = {"oldpeak": 10}


def count_ops(qc: QuantumCircuit, coupling_map=None, opt_level: int = OPT_LEVEL, seed: int = TRANSPILE_SEED) -> dict:
    """Transpile to {cx, rz, sx, x} and return CX count, depth and one-qubit count."""
    tq = transpile(qc, basis_gates=BASIS_GATES, optimization_level=opt_level,
                   seed_transpiler=seed, coupling_map=coupling_map)
    ops = tq.count_ops()
    cx = int(ops.get("cx", 0))
    oneq = int(sum(v for k, v in ops.items() if k not in ("cx", "measure", "barrier", "save_probabilities")))
    return {"cx": cx, "depth": int(tq.depth()), "oneq": oneq, "qubits": int(tq.num_qubits)}


# --------------------------------------------------------------------------
# Model B: compiled bitmap blocks
# --------------------------------------------------------------------------

def _gray_rank(i: int) -> int:
    r = 0
    while i:
        r ^= i
        i >>= 1
    return r


def _minterm_pass(qc: QuantumCircuit, idx: Sequence, indices: Iterable[int], action) -> None:
    """Apply ``action`` controlled on |index = i> for each i, sharing X layers.

    Indices are visited in Gray-code order so that consecutive patterns differ in
    few bits and the X conjugations between them partly cancel.
    """
    n = len(idx)
    cur = [0] * n
    for i in sorted(indices, key=_gray_rank):
        want = [1 - ((i >> q) & 1) for q in range(n)]
        for q in range(n):
            if cur[q] != want[q]:
                qc.x(idx[q])
                cur[q] = want[q]
        action()
    for q in range(n):
        if cur[q]:
            qc.x(idx[q])


def bitmap_flag_block(qc: QuantumCircuit, idx: Sequence, flag, true_indices: Iterable[int], N: int) -> None:
    """Write f(i) into ``flag`` for the bitmap f of one predicate (self-inverse)."""
    true_set = set(int(i) for i in true_indices)
    if len(true_set) > N // 2:
        qc.x(flag)
        pattern = set(range(N)) - true_set
    else:
        pattern = true_set
    if not pattern:
        return
    _minterm_pass(qc, idx, pattern, lambda: qc.mcx(list(idx), flag))


def bitmap_phase_block(qc: QuantumCircuit, idx: Sequence, true_indices: Iterable[int], N: int) -> None:
    """Phase oracle (-1)^{f(i)} for one bitmap, without a flag qubit.

    Flipping the phase of the complement differs only by a global phase, so the
    smaller of the two sets is used.
    """
    true_set = set(int(i) for i in true_indices)
    pattern = set(range(N)) - true_set if len(true_set) > N // 2 else true_set
    if not pattern:
        return
    n = len(idx)
    if n == 1:
        def act():
            qc.z(idx[0])
    else:
        def act():
            qc.h(idx[n - 1])
            qc.mcx(list(idx[: n - 1]), idx[n - 1])
            qc.h(idx[n - 1])
    _minterm_pass(qc, idx, pattern, act)


def _mark_flags(qc: QuantumCircuit, flags: Sequence) -> None:
    K = len(flags)
    if K == 1:
        qc.z(flags[0])
    elif K == 2:
        qc.cz(flags[0], flags[1])
    else:
        qc.h(flags[K - 1])
        qc.mcx(list(flags[: K - 1]), flags[K - 1])
        qc.h(flags[K - 1])


def bitmap_oracle(N: int, truths: Sequence[Iterable[int]], order: Sequence[int] | None = None,
                  extra_ancillas: int = 0) -> QuantumCircuit:
    """Single-stage phase oracle for a conjunction in the compiled-bitmap model.

    ``truths[j]`` is the set of record indices satisfying predicate j; ``order`` is
    the predicate order of the compute half (the uncompute half is reversed).
    """
    n = int(round(math.log2(N)))
    K = len(truths)
    order = list(range(K)) if order is None else list(order)
    idx = QuantumRegister(n, "i")
    fl = QuantumRegister(K, "f")
    regs = [idx, fl]
    if extra_ancillas:
        regs.append(QuantumRegister(extra_ancillas, "a"))
    qc = QuantumCircuit(*regs, name="bitmap_oracle")
    for j in order:
        bitmap_flag_block(qc, idx, fl[j], truths[j], N)
    _mark_flags(qc, [fl[j] for j in order])
    for j in reversed(order):
        bitmap_flag_block(qc, idx, fl[j], truths[j], N)
    return qc


def bitmap_block_circuit(N: int, true_indices: Iterable[int], K: int = 1) -> QuantumCircuit:
    """One flag-compute block on an (n + K)-qubit register (other flags idle)."""
    n = int(round(math.log2(N)))
    idx = QuantumRegister(n, "i")
    fl = QuantumRegister(K, "f")
    qc = QuantumCircuit(idx, fl, name="bitmap_block")
    bitmap_flag_block(qc, idx, fl[0], true_indices, N)
    return qc


def marked_set_oracle(N: int, marked: Iterable[int], K: int = 0) -> QuantumCircuit:
    """Phase oracle written from the marked set itself (presupposes the answer)."""
    n = int(round(math.log2(N)))
    idx = QuantumRegister(n, "i")
    regs = [idx]
    if K:
        regs.append(QuantumRegister(K, "f"))
    qc = QuantumCircuit(*regs, name="marked_set_oracle")
    bitmap_phase_block(qc, idx, marked, N)
    return qc


def diffusion(n: int, idle: int = 0) -> QuantumCircuit:
    """Grover diffusion 2|s><s| - I on n qubits (up to global phase)."""
    idx = QuantumRegister(n, "i")
    regs = [idx]
    if idle:
        regs.append(QuantumRegister(idle, "f"))
    qc = QuantumCircuit(*regs, name="diffusion")
    qc.h(idx)
    qc.x(idx)
    if n == 1:
        qc.z(idx[0])
    else:
        qc.h(idx[n - 1])
        qc.mcx(list(idx[: n - 1]), idx[n - 1])
        qc.h(idx[n - 1])
    qc.x(idx)
    qc.h(idx)
    return qc


def zero_reflection(n: int, idle: int = 0) -> QuantumCircuit:
    """Reflection about |0...0> on n qubits (up to global phase)."""
    idx = QuantumRegister(n, "i")
    regs = [idx]
    if idle:
        regs.append(QuantumRegister(idle, "f"))
    qc = QuantumCircuit(*regs, name="zero_reflection")
    qc.x(idx)
    if n == 1:
        qc.z(idx[0])
    else:
        qc.h(idx[n - 1])
        qc.mcx(list(idx[: n - 1]), idx[n - 1])
        qc.h(idx[n - 1])
    qc.x(idx)
    return qc


def grover_circuit(oracle: QuantumCircuit, n: int, k: int, measure: bool = False) -> QuantumCircuit:
    """H^n followed by k rounds of (oracle, diffusion); index register is qubits 0..n-1."""
    width = oracle.num_qubits
    qc = QuantumCircuit(width, n if measure else 0)
    qc.h(range(n))
    D = diffusion(n, idle=width - n)
    for _ in range(k):
        qc.compose(oracle, range(width), inplace=True)
        qc.compose(D, range(width), inplace=True)
    if measure:
        qc.measure(range(n), range(n))
    return qc


# --------------------------------------------------------------------------
# Model A: attribute-access (comparator) blocks
# --------------------------------------------------------------------------

def _integer_threshold(feature: str, op: str, value: float) -> tuple[int, bool]:
    """Return (integer threshold, geq) such that the predicate is x >= t (or x < t)."""
    scale = ATTRIBUTE_SCALE.get(feature, 1)
    v = float(value) * scale
    if op == ">":
        return int(math.floor(v + 1e-9)) + 1, True
    if op == "<":
        return int(math.ceil(v - 1e-9)), False
    raise ValueError(op)


@lru_cache(maxsize=None)
def comparator_block_counts(feature: str, op: str, value: float) -> dict:
    """Compiled cost of one predicate on a loaded attribute register (model A)."""
    b = ATTRIBUTE_BITS[feature]
    qc = attribute_predicate_circuit(feature, op, value)
    out = count_ops(qc)
    out["bits"] = b
    return out


def attribute_predicate_circuit(feature: str, op: str, value: float) -> QuantumCircuit:
    """Circuit on [attribute (b), flag, ancillas] computing the predicate into flag."""
    b = ATTRIBUTE_BITS[feature]
    if op == "==":
        v = int(round(float(value) * ATTRIBUTE_SCALE.get(feature, 1)))
        a = QuantumRegister(b, "x")
        f = QuantumRegister(1, "flag")
        anc = QuantumRegister(max(1, b - 2), "anc")
        qc = QuantumCircuit(a, f, anc)
        zeros = [q for q in range(b) if not (v >> q) & 1]
        for q in zeros:
            qc.x(a[q])
        qc.mcx(list(a), f[0])
        for q in zeros:
            qc.x(a[q])
        return qc
    t, geq = _integer_threshold(feature, op, value)
    t = max(0, min(t, 2 ** b))
    gate = IntegerComparatorGate(b, t, geq=geq)
    a = QuantumRegister(b, "x")
    f = QuantumRegister(1, "flag")
    anc = QuantumRegister(b, "anc")
    qc = QuantumCircuit(a, f, anc)
    qc.append(gate, list(a) + [f[0]])
    return qc


@lru_cache(maxsize=None)
def mark_flags_counts(K: int, idle: int = 8) -> dict:
    f = QuantumRegister(K, "f")
    regs = [f]
    if idle:
        regs.append(QuantumRegister(idle, "a"))
    qc = QuantumCircuit(*regs)
    _mark_flags(qc, list(f))
    return count_ops(qc)


@lru_cache(maxsize=None)
def diffusion_counts(n: int, idle: int = 0) -> dict:
    return count_ops(diffusion(n, idle=idle))


@lru_cache(maxsize=None)
def zero_reflection_counts(n: int, idle: int = 0) -> dict:
    return count_ops(zero_reflection(n, idle=idle))


def attribute_oracle_counts(conditions: Sequence) -> dict:
    """Compositional model-A oracle cost: compute, mark, uncompute (sequential)."""
    cx = depth = oneq = 0
    for c in conditions:
        cc = comparator_block_counts(c.feature, c.op, float(c.value))
        cx += 2 * cc["cx"]
        depth += 2 * cc["depth"]
        oneq += 2 * cc["oneq"]
    mk = mark_flags_counts(len(conditions))
    return {"cx": cx + mk["cx"], "depth": depth + mk["depth"], "oneq": oneq + mk["oneq"]}


def attribute_oracle_circuit(conditions: Sequence, order: Sequence[int] | None = None,
                             shared_ancillas: bool = True) -> QuantumCircuit:
    """Full model-A oracle on separate attribute registers (data loading excluded).

    With ``shared_ancillas`` the comparators share one ancilla register and run
    sequentially; otherwise each has its own and they can run in parallel.
    """
    K = len(conditions)
    order = list(range(K)) if order is None else list(order)
    attr_regs = [QuantumRegister(ATTRIBUTE_BITS[c.feature], f"x{j}") for j, c in enumerate(conditions)]
    fl = QuantumRegister(K, "f")
    bmax = max(ATTRIBUTE_BITS[c.feature] for c in conditions)
    if shared_ancillas:
        anc_regs = [QuantumRegister(bmax, "anc")]
    else:
        anc_regs = [QuantumRegister(ATTRIBUTE_BITS[c.feature], f"anc{j}") for j, c in enumerate(conditions)]
    qc = QuantumCircuit(*attr_regs, fl, *anc_regs)

    def block(j: int) -> None:
        c = conditions[j]
        sub = attribute_predicate_circuit(c.feature, c.op, float(c.value))
        b = ATTRIBUTE_BITS[c.feature]
        anc = anc_regs[0] if shared_ancillas else anc_regs[j]
        n_anc = sub.num_qubits - b - 1
        qubits = list(attr_regs[j]) + [fl[j]] + list(anc[:n_anc])
        qc.compose(sub, qubits, inplace=True)

    for j in order:
        block(j)
    _mark_flags(qc, [fl[j] for j in order])
    for j in reversed(order):
        block(j)  # comparators and X-conjugated MCX are self-inverse up to ancilla reset
    return qc
