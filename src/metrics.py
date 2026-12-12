from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def retrieval_metrics(true_set: Iterable[int], retrieved_set: Iterable[int], lambda_fn: float = 5.0, lambda_fp: float = 1.0) -> dict:
    true_set = set(map(int, true_set))
    retrieved_set = set(map(int, retrieved_set))
    tp = len(true_set & retrieved_set)
    fp = len(retrieved_set - true_set)
    fn = len(true_set - retrieved_set)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "false_negative_rate": fn / len(true_set) if true_set else 0.0,
        "clinical_loss": lambda_fn * fn + lambda_fp * fp,
    }


def grover_success_probability(N: int, M: int, iterations: int) -> float:
    if M <= 0:
        return 0.0
    if M >= N:
        return 1.0
    theta = math.asin(math.sqrt(M / N))
    return float(math.sin((2 * iterations + 1) * theta) ** 2)


def optimal_iterations(N: int, M: int) -> int:
    if M <= 0:
        return 0
    return max(0, int(math.floor(math.pi / 4.0 * math.sqrt(N / M))))


def adaptive_iterations(N: int, M_estimate: int | None = None) -> int:
    # Unknown-M schedule: a conservative BBHT-like single-stage proxy that
    # avoids using the true M in the main CARE adaptive method.
    if N <= 2:
        return 1
    return max(1, int(round(math.sqrt(N) / 2.0)))


def bbht_schedule(N: int, seed: int, growth: float = 1.2, max_rounds: int = 8) -> list[int]:
    """Unknown-M Grover schedule inspired by Boyer-Brassard-Hoyer-Tapp.

    The schedule does not use the true marked count. Each round samples a
    Grover iteration count below a growing bound, capped by sqrt(N).
    """
    rng = np.random.default_rng(seed)
    max_m = max(1, int(math.ceil(math.sqrt(N))))
    m = 1
    schedule: list[int] = []
    for _ in range(max_rounds):
        upper = max(1, min(max_m, int(math.ceil(m))))
        schedule.append(int(rng.integers(0, upper)))
        if upper >= max_m:
            break
        m = min(max_m, math.ceil(growth * upper))
    return schedule


def bbht_success_probability(N: int, M: int, schedule: list[int]) -> tuple[float, int]:
    fail = 1.0
    calls = 0
    for r in schedule:
        p = grover_success_probability(N, M, r)
        fail *= 1.0 - p
        calls += 2 * r + 1
    return float(1.0 - fail), int(calls)


# ---------------------------------------------------------------------------
# v3 profile: exact iteration rule, iteration-dependent noise and verified search
# ---------------------------------------------------------------------------

def exact_iterations(N: int, M: int) -> int:
    """k_opt = round(pi / (4 theta) - 1/2), theta = asin(sqrt(M/N)) (Boyer et al.)."""
    if M <= 0 or M >= N:
        return 0
    theta = math.asin(math.sqrt(M / N))
    return max(0, int(round(math.pi / (4.0 * theta) - 0.5)))


def iteration_survival(cx_per_iteration: float, oneq_per_iteration: float, p2: float, p1: float | None = None) -> float:
    """lambda = (1 - p2)^CX_it * (1 - p1)^oneq_it, with p1 = p2 / 10 unless given."""
    if p1 is None:
        p1 = p2 / 10.0
    return float((1.0 - p2) ** cx_per_iteration * (1.0 - p1) ** oneq_per_iteration)


def ideal_true_hit_probability(N: int, M_marked: int, M_true_marked: int, k: int, M_true: int | None = None) -> float:
    """Noise-free probability that one measurement returns a true match.

    The oracle marks M_marked records, M_true_marked of which are true matches (complete
    data). After k iterations the marked records share P_k(M_marked, N) uniformly and the
    unmarked records share 1 - P_k uniformly, so

        P(true hit) = P_k * M_true_marked / M_marked + (1 - P_k) * (M_true - M_true_marked) / (N - M_marked).

    The second term counts true matches the oracle does not mark (strict missing-data
    policy); it is zero when every true match is marked (no missing data, or the
    candidate-preserving policy) and is omitted when M_true is None.
    """
    if M_marked <= 0:
        return float("nan")
    p = grover_success_probability(N, M_marked, k)
    hit = p * (M_true_marked / M_marked)
    if M_true is not None and M_true > M_true_marked and N > M_marked:
        hit += (1.0 - p) * (M_true - M_true_marked) / (N - M_marked)
    return float(hit)


def noisy_true_hit_probability(
    N: int,
    n_qubits: int,
    M_marked: int,
    M_true_marked: int,
    k: int,
    survival: float,
    readout: float,
    M_true: int | None = None,
) -> float:
    """Realised single-shot success under global depolarising noise and readout error.

    P = (1 - pro)^n [lambda^k P_true + (1 - lambda^k) M_true/N] + (1 - (1 - pro)^n) M_true/N,
    with P_true from ideal_true_hit_probability. M_true (all true matches) defaults to
    M_true_marked.
    """
    if M_true is None:
        M_true = M_true_marked
    p_true = ideal_true_hit_probability(N, M_marked, M_true_marked, k, M_true=M_true)
    if not math.isfinite(p_true):
        return float("nan")
    uniform = M_true / N
    keep = (1.0 - readout) ** n_qubits
    lk = survival ** k
    return float(keep * (lk * p_true + (1.0 - lk) * uniform) + (1.0 - keep) * uniform)


def total_circuit_cost(k: int, cost_per_iteration: float, n_qubits: int) -> float:
    """C_total(k) = k * C_it + 2n (n Hadamards and n measurements)."""
    return float(k * cost_per_iteration + 2 * n_qubits)


def expected_cost_to_success(cost: float, p_success: float, floor: float = 1e-12) -> float:
    """ECS = C / P for one circuit repeated until a verified hit (inf if P is zero)."""
    if not math.isfinite(p_success) or p_success <= floor:
        return float("inf")
    return float(cost / p_success)


def schedule_expected_cost(costs: list[float], probs: list[float]) -> tuple[float, float, float]:
    """Expected cost of one pass of a schedule that stops at the first verified hit.

    E[C] = sum_r C_r prod_{s<r} (1 - P_s); one pass succeeds with probability
    1 - prod_r (1 - P_r); restarting after a failed pass gives ECS = E[C] / P_pass.
    Returns (E[C], P_pass, ECS).
    """
    reach = 1.0
    expected = 0.0
    for c, p in zip(costs, probs, strict=True):
        expected += c * reach
        reach *= 1.0 - p
    p_pass = 1.0 - reach
    return float(expected), float(p_pass), expected_cost_to_success(expected, p_pass)


def schedule_expected_sum(values: list[float], probs: list[float]) -> float:
    """sum_r v_r prod_{s<r}(1 - P_s): expectation of a per-round quantity under early stopping."""
    reach = 1.0
    total = 0.0
    for v, p in zip(values, probs, strict=True):
        total += v * reach
        reach *= 1.0 - p
    return float(total)


def ci95(values: Iterable[float]) -> tuple[float, float]:
    vals = np.asarray(list(values), dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return (float("nan"), float("nan"))
    if len(vals) == 1:
        return (float(vals[0]), float(vals[0]))
    mean = float(vals.mean())
    half = 1.96 * float(vals.std(ddof=1)) / math.sqrt(len(vals))
    return mean - half, mean + half
