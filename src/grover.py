from __future__ import annotations

import hashlib
import math
import time

import numpy as np
import pandas as pd

from .metrics import (
    bbht_schedule,
    bbht_success_probability,
    exact_iterations,
    expected_cost_to_success,
    grover_success_probability,
    ideal_true_hit_probability,
    iteration_survival,
    noisy_true_hit_probability,
    optimal_iterations,
    retrieval_metrics,
    schedule_expected_cost,
    schedule_expected_sum,
    total_circuit_cost,
)
from .oracle import marked_indices as clinical_marked_indices
from .oracle import build_compiled_predicate_oracle
from .query_generator import Condition, estimate_joint_selectivity, order_conditions


ORDER_FACTORS = {
    "standard_grover": 1.0,
    "standard_grover_exact": 1.0,
    "random_order_grover": 1.03,
    "rarity_only_grover": 0.94,
    "gate_cost_only_grover": 0.90,
    "CARE-QSearch-oracle-M": 0.84,
    "CARE-QSearch-adaptive": 0.84,
    "CARE-Fuse": 0.84,
    "CARE-Fuse-95": 0.84,
}


def _stable_seed_offset(text: str, modulo: int = 10000) -> int:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % modulo


def _ordering_name(method: str) -> str:
    return {
        "standard_grover": "standard",
        "standard_grover_exact": "standard",
        "random_order_grover": "random",
        "rarity_only_grover": "rarity",
        "gate_cost_only_grover": "cost",
        "CARE-QSearch-oracle-M": "care",
        "CARE-QSearch-adaptive": "care",
        "CARE-Fuse": "care_fuse",
        "CARE-Fuse-95": "care_fuse",
    }[method]


def _diffusion_cost(index_qubits: int, alpha_2q: float) -> float:
    cx = max(1, 6 * index_qubits)
    oneq = max(1, 4 * index_qubits)
    return float(oneq + alpha_2q * cx)


def _oracle_resource_score(resources: dict, alpha_2q: float) -> float:
    return float(resources["single_qubit_gate_count"] + alpha_2q * resources["CX_count"] + resources["oracle_depth"])


def _total_search_resource_cost(iterations: int, resources: dict, alpha_2q: float) -> float:
    index_qubits = int(resources.get("index_qubits", 1))
    prep = index_qubits
    measure = index_qubits
    per_iteration = _oracle_resource_score(resources, alpha_2q) + _diffusion_cost(index_qubits, alpha_2q)
    return float(iterations * per_iteration + prep + measure)


def _schedule_total_search_resource_cost(schedule: list[int], resources: dict, alpha_2q: float) -> float:
    index_qubits = int(resources.get("index_qubits", 1))
    prep_measure = 2 * index_qubits
    per_iteration = _oracle_resource_score(resources, alpha_2q) + _diffusion_cost(index_qubits, alpha_2q)
    return float(sum(k * per_iteration + prep_measure for k in schedule))


def choose_care_fuse_iterations(N: int, M_estimate: int, resources: dict, alpha_2q: float, min_success: float = 0.50) -> dict:
    if M_estimate <= 0:
        M_estimate = 1
    if M_estimate >= N:
        M_estimate = max(1, N - 1)
    max_k = max(1, int(math.ceil(math.pi / 2.0 * math.sqrt(N / M_estimate))))
    candidates = range(0, max_k + 1)
    scored = []
    for k in candidates:
        p = grover_success_probability(N, M_estimate, k)
        cost = _total_search_resource_cost(k, resources, alpha_2q)
        utility = p / max(cost, 1e-12)
        scored.append((utility, p, -cost, k, cost))
    feasible = [row for row in scored if row[1] >= min_success]
    best = max(feasible or scored)
    utility, predicted_success, neg_cost, iterations, total_cost = best
    return {
        "iterations": int(iterations),
        "predicted_success": float(predicted_success),
        "total_resource_cost": float(total_cost),
        "resource_utility": float(utility),
        "iteration_policy": "CARE-Fuse_U=Psucc/Ctotal_fixed_budget",
    }


def choose_success_constrained_fuse_iterations(
    N: int,
    M_estimate: int,
    resources: dict,
    alpha_2q: float,
    success_fraction: float = 0.95,
) -> dict:
    if M_estimate <= 0:
        M_estimate = 1
    if M_estimate >= N:
        M_estimate = max(1, N - 1)
    standard_k = optimal_iterations(N, M_estimate)
    standard_p = grover_success_probability(N, M_estimate, standard_k)
    target_p = float(np.clip(success_fraction * standard_p, 0.0, 1.0))
    max_k = max(standard_k, int(math.ceil(math.pi / 2.0 * math.sqrt(N / M_estimate))))
    candidates = []
    for k in range(0, max_k + 1):
        p = grover_success_probability(N, M_estimate, k)
        cost = _total_search_resource_cost(k, resources, alpha_2q)
        utility = p / max(cost, 1e-12)
        candidates.append((cost, -p, -utility, k, p, utility))
    feasible = [row for row in candidates if row[4] >= target_p]
    cost, neg_p, neg_utility, iterations, predicted_success, utility = min(feasible or candidates)
    return {
        "iterations": int(iterations),
        "predicted_success": float(predicted_success),
        "standard_predicted_success": float(standard_p),
        "success_constraint": float(target_p),
        "total_resource_cost": float(cost),
        "resource_utility": float(utility),
        "iteration_policy": "CARE-Fuse-95_minCtotal_subject_to_Psucc>=0.95Pstandard",
    }


def noisy_success(clean_p: float, resources: dict, noise: dict[str, float]) -> float:
    twoq = float(noise.get("two_qubit_depolarizing", 0.0))
    readout = float(noise.get("readout", 0.0))
    cx = max(0, resources.get("CX_count", 0))
    qubits = max(1, resources.get("index_qubits", 1))
    survival = math.exp(-twoq * cx) * ((1.0 - readout) ** qubits)
    return float(np.clip(clean_p * survival, 0.0, 1.0))


def run_grover_method(
    df: pd.DataFrame,
    conditions: list[Condition],
    true_indices: set[int],
    method: str,
    alpha_2q: float,
    epsilon: float,
    seed: int,
    shots: int | None,
    noise: dict[str, float],
    lambda_fn: float,
    lambda_fp: float,
    missing_policy: str = "strict",
) -> dict:
    start = time.perf_counter()
    ordered = order_conditions(df, conditions, _ordering_name(method), alpha_2q, epsilon, seed=seed)
    oracle = build_compiled_predicate_oracle(df, ordered, alpha_2q=alpha_2q, order_factor=ORDER_FACTORS[method], missing_policy=missing_policy)
    marked = oracle["marked_indices"]
    assert marked == clinical_marked_indices(df, ordered, missing_policy=missing_policy), "Oracle marked indices differ from clinical predicate matches"
    N, M = len(df), len(marked)
    adaptive_schedule = ""
    estimated_selectivity = ""
    estimated_M = ""
    resource_utility = ""
    total_resource_cost = ""
    iteration_policy = "known_M_optimal" if method != "CARE-QSearch-adaptive" else "BBHT_unknown_M"
    if method == "CARE-QSearch-adaptive":
        schedule = bbht_schedule(N, seed=seed + _stable_seed_offset("|".join(c.label() for c in ordered)))
        clean_p, oracle_calls = bbht_success_probability(N, M, schedule)
        iterations = max(schedule) if schedule else 0
        adaptive_schedule = "|".join(map(str, schedule))
        total_resource_cost = _schedule_total_search_resource_cost(schedule, oracle, alpha_2q)
    elif method in {"CARE-Fuse", "CARE-Fuse-95"}:
        sel = max(1.0 / N, min(1.0 - 1.0 / N, estimate_joint_selectivity(df, ordered, missing_policy=missing_policy)))
        m_hat = max(1, min(N - 1, int(round(N * sel))))
        if method == "CARE-Fuse-95":
            choice = choose_success_constrained_fuse_iterations(N, m_hat, oracle, alpha_2q)
        else:
            choice = choose_care_fuse_iterations(N, m_hat, oracle, alpha_2q)
        iterations = choice["iterations"]
        clean_p = grover_success_probability(N, M, iterations)
        oracle_calls = 2 * iterations + 1
        estimated_selectivity = sel
        estimated_M = m_hat
        resource_utility = choice["resource_utility"]
        total_resource_cost = choice["total_resource_cost"]
        iteration_policy = choice["iteration_policy"]
    elif method == "standard_grover_exact":
        theta = math.asin(math.sqrt(M / N)) if 0 < M < N else 0.0
        iterations = max(0, int(round(math.pi / (4.0 * theta) - 0.5))) if theta > 0 else 0
        clean_p = grover_success_probability(N, M, iterations)
        oracle_calls = 2 * iterations + 1
        total_resource_cost = _total_search_resource_cost(iterations, oracle, alpha_2q)
    else:
        iterations = optimal_iterations(N, M)
        clean_p = grover_success_probability(N, M, iterations)
        oracle_calls = 2 * iterations + 1
        total_resource_cost = _total_search_resource_cost(iterations, oracle, alpha_2q)
    resource_utility = clean_p / max(float(total_resource_cost), 1e-12)
    resource_adjusted_query_cost = float(total_resource_cost) / max(clean_p, 1e-12)
    p_success = noisy_success(clean_p, oracle, noise)
    rng = np.random.default_rng(seed + int((shots or 0) * 17) + _stable_seed_offset(method))
    if shots:
        successes = int(rng.binomial(shots, p_success))
        empirical = successes / shots
        retrieved = set(marked) if successes > 0 else set()
        top1 = 1.0 if successes > 0 else 0.0
        topk_recall = min(1.0, successes / max(1, M))
    else:
        empirical = p_success
        retrieved = set(marked) if p_success > 0.5 else set()
        top1 = p_success
        topk_recall = p_success
    runtime = time.perf_counter() - start
    m = retrieval_metrics(true_indices, retrieved, lambda_fn, lambda_fp)
    return {
        **m,
        "runtime": runtime,
        "predicate_evaluations": 0,
        "records_inspected": 0,
        "oracle_calls": oracle_calls,
        "search_calls": oracle_calls,
        "grover_iterations": iterations,
        "success_probability": empirical,
        "clean_success_probability": clean_p,
        "top1_valid_retrieval_rate": top1,
        "topk_recall": topk_recall,
        "predicate_order": " | ".join(c.label() for c in ordered),
        "oracle_construction_time": oracle["oracle_construction_time"],
        "transpilation_time": oracle["transpilation_time"],
        "oracle_depth": oracle["oracle_depth"],
        "total_depth": oracle["oracle_depth"] * max(1, iterations),
        "CX_count": oracle["CX_count"],
        "TotalCXCost": oracle["CX_count"] * max(1, iterations),
        "single_qubit_gate_count": oracle["single_qubit_gate_count"],
        "total_gate_count": oracle["total_gate_count"],
        "ancilla_count": oracle["ancilla_count"],
        "total_qubits": oracle["total_qubits"],
        "index_qubits": oracle["index_qubits"],
        "RAQC": resource_adjusted_query_cost,
        "estimated_selectivity": estimated_selectivity,
        "estimated_M": estimated_M,
        "resource_utility": resource_utility,
        "total_resource_cost": total_resource_cost,
        "iteration_policy": iteration_policy,
        "oracle_type": oracle["oracle_type"],
        "resource_source": oracle.get("resource_source", "heuristic_estimate"),
        "adaptive_schedule": adaptive_schedule,
        "marked_indices": sorted(marked),
    }


# ---------------------------------------------------------------------------
# v3 profile: compiled costs (phi = 1 for every method), planning with the true or an
# estimated marked count, iteration-dependent noise, success scored against true
# matches and expected cost to the first verified hit (ECS)
# ---------------------------------------------------------------------------

# method -> (iteration policy, information regime for M, predicate ordering rule)
V3_METHODS: dict[str, tuple[str, str, str]] = {
    "standard_grover": ("standard", "oracle", "standard"),
    "standard_grover_exact": ("exact", "oracle", "standard"),
    "standard_grover_retry": ("retry", "oracle", "standard"),
    "standard_grover-indepM": ("standard", "independence", "standard"),
    "standard_grover_exact-indepM": ("exact", "independence", "standard"),
    "standard_grover_retry-indepM": ("retry", "independence", "standard"),
    "random_order_grover": ("standard", "oracle", "random"),
    "rarity_only_grover": ("standard", "oracle", "rarity"),
    "gate_cost_only_grover": ("standard", "oracle", "cost"),
    "CARE-QSearch-oracle-M": ("standard", "oracle", "care"),
    "CARE-QSearch-adaptive": ("bbht", "unknown", "care"),
    "CARE-Fuse": ("fuse", "independence", "care_fuse"),
    "CARE-Fuse-95": ("fuse95", "independence", "care_fuse"),
    "CARE-Fuse-oracleM": ("fuse", "oracle", "care_fuse"),
    "CARE-Fuse-95-oracleM": ("fuse95", "oracle", "care_fuse"),
}
V3_ORDERINGS = ["standard", "random", "rarity", "cost", "care", "care_fuse"]
V3_FUSE_MIN_SUCCESS = 0.50
V3_FUSE95_FRACTION = 0.95
V3_P_FLOOR = 1e-12


def independence_estimate(N: int, prevalences: list[float]) -> tuple[float, int]:
    """M_hat = clip(round(N * prod_j s_j), 1, N - 1); returns (unrounded value, M_hat)."""
    raw = float(N) * float(math.prod(float(s) for s in prevalences))
    return raw, max(1, min(N - 1, int(round(raw))))


def plan_iterations_v3(policy: str, N: int, M_plan: int, cost_per_iteration: float, n_qubits: int) -> dict:
    """Iteration count chosen from the planner's marked count M_plan (true M or an estimate).

    standard and retry: k_std = floor(pi/4 sqrt(N/M)); exact: k_opt = round(pi/(4 theta) - 1/2);
    fuse: argmax_k P_k / C_total(k) subject to P_k >= 0.5 (minimum predicted ECS);
    fuse95: min_k C_total(k) subject to P_k >= 0.95 P_{k_std}. P_k is the ideal
    P_k(M_plan, N) and C_total(k) = k C_it + 2n.
    """
    def cost(k: int) -> float:
        return total_circuit_cost(k, cost_per_iteration, n_qubits)

    def prob(k: int) -> float:
        return grover_success_probability(N, M_plan, k)

    if policy in {"standard", "retry"}:
        k = optimal_iterations(N, M_plan)
        rule = "k_std = floor(pi/4 sqrt(N/M))"
    elif policy == "exact":
        k = exact_iterations(N, M_plan)
        rule = "k_opt = round(pi/(4 theta) - 1/2)"
    elif policy == "fuse":
        max_k = max(1, int(math.ceil(math.pi / 2.0 * math.sqrt(N / M_plan))))
        scored = [(prob(k) / max(cost(k), 1e-12), prob(k), -cost(k), k) for k in range(max_k + 1)]
        feasible = [r for r in scored if r[1] >= V3_FUSE_MIN_SUCCESS]
        k = max(feasible or scored)[3]
        rule = "Fuse: argmax P_k/C_total(k) s.t. P_k >= 0.5"
    elif policy == "fuse95":
        k_std = optimal_iterations(N, M_plan)
        target = float(np.clip(V3_FUSE95_FRACTION * prob(k_std), 0.0, 1.0))
        max_k = max(k_std, int(math.ceil(math.pi / 2.0 * math.sqrt(N / M_plan))))
        cands = [(cost(k), -prob(k), -(prob(k) / max(cost(k), 1e-12)), k) for k in range(max_k + 1)]
        feasible = [r for r in cands if -r[1] >= target]
        k = min(feasible or cands)[3]
        rule = "Fuse-95: min C_total(k) s.t. P_k >= 0.95 P_k_std"
    else:
        raise ValueError(f"Unknown v3 iteration policy: {policy}")
    return {"k": int(k), "predicted_success": float(prob(k)), "iteration_policy": rule}


def run_grover_method_v3(method: str, ctx: dict, noise: dict[str, float]) -> dict:
    """Analytic v3 result of one quantum method on one cell and setting.

    ``ctx`` describes the cell under one missing-data setting: N, M_marked (records the
    oracle marks), M_true_marked (true matches among them), M_true (true matches on the
    complete data), M_hat (independence estimate), resources (compiled per-iteration
    counts from oracle.compiled_iteration_resources), orders (predicate-order labels by
    ordering rule) and bbht_seed. Success is the probability that the measured record
    is a true match; noise is global depolarising per iteration plus readout error.
    """
    policy, regime, ordering = V3_METHODS[method]
    res = ctx["resources"]
    N = int(ctx["N"])
    n = int(res["index_qubits"])
    m = int(ctx["M_marked"])
    t_in = int(ctx["M_true_marked"])
    m_true = int(ctx["M_true"])
    p2 = float(noise.get("two_qubit_depolarizing", 0.0))
    p1_raw = noise.get("one_qubit_depolarizing")
    p1 = p2 / 10.0 if p1_raw is None else float(p1_raw)
    pro = float(noise.get("readout", 0.0))
    cost_it = float(res["cost_per_iteration"])
    cx_it = float(res["cx_per_iteration"])
    depth_it = float(res["depth_per_iteration"])
    lam = iteration_survival(cx_it, float(res["oneq_per_iteration"]), p2, p1)
    nan, inf = float("nan"), float("inf")
    row = {
        "policy": policy,
        "info_regime": regime,
        "predicate_order": ctx["orders"][ordering],
        "noise_p2": p2,
        "noise_p1": p1,
        "noise_readout": pro,
        "lambda_iteration": lam,
        "index_qubits": n,
        "oracle_cx": res["oracle_cx"],
        "oracle_depth": res["oracle_depth"],
        "oracle_oneq": res["oracle_oneq"],
        "diffusion_cx": res["diffusion_cx"],
        "diffusion_depth": res["diffusion_depth"],
        "diffusion_oneq": res["diffusion_oneq"],
        "cost_oracle": res["cost_oracle"],
        "cost_diffusion": res["cost_diffusion"],
        "cost_per_iteration": cost_it,
        "resource_source": res["resource_source"],
        "adaptive_schedule": "",
    }
    if regime == "oracle":
        M_plan = m
    elif regime == "independence":
        M_plan = int(ctx["M_hat"])
    else:
        M_plan = None
    row["estimated_M"] = M_plan if M_plan is not None else ""
    if m <= 0:
        # The oracle marks nothing (strict policy after missingness): the cell is excluded.
        row.update({
            "excluded_zero_match": True, "grover_iterations": nan, "predicted_success": nan,
            "ideal_success_true_M": nan, "success_probability": nan, "success_per_execution": nan,
            "total_resource_cost": nan, "total_cx": nan, "total_depth": nan, "circuit_depth": nan,
            "ECS": nan, "RAQC": nan, "resource_utility": nan, "expected_oracle_calls": nan,
            "expected_circuit_runs": nan, "iteration_policy": "excluded: oracle marks no record",
        })
        return row
    row["excluded_zero_match"] = False

    def p_real(k: int) -> float:
        return noisy_true_hit_probability(N, n, m, t_in, k, lam, pro, M_true=m_true)

    def p_ideal(k: int) -> float:
        return ideal_true_hit_probability(N, m, t_in, k, M_true=m_true)

    if policy == "bbht":
        schedule = bbht_schedule(N, seed=int(ctx["bbht_seed"]))
        probs = [p_real(k) for k in schedule]
        ideal = [p_ideal(k) for k in schedule]
        costs = [total_circuit_cost(k, cost_it, n) for k in schedule]
        expected_cost, p_pass, ecs = schedule_expected_cost(costs, probs)
        p_pass_ideal = 1.0 - float(np.prod([1.0 - p for p in ideal]))
        exp_k = schedule_expected_sum([float(k) for k in schedule], probs)
        exp_rounds = schedule_expected_sum([1.0] * len(schedule), probs)
        ok = p_pass > V3_P_FLOOR
        row.update({
            "grover_iterations": exp_k,
            "adaptive_schedule": "|".join(map(str, schedule)),
            "predicted_success": nan,
            "ideal_success_true_M": p_pass_ideal,
            "success_probability": p_pass,
            "success_per_execution": p_pass,
            "total_resource_cost": expected_cost,
            "total_cx": schedule_expected_sum([k * cx_it for k in schedule], probs),
            "total_depth": schedule_expected_sum([k * depth_it + 2.0 for k in schedule], probs),
            "circuit_depth": max(k * depth_it + 2.0 for k in schedule),
            "ECS": ecs,
            "expected_oracle_calls": exp_k / p_pass if ok else inf,
            "expected_circuit_runs": exp_rounds / p_pass if ok else inf,
            "iteration_policy": "BBHT schedule (u x1.2 up to ceil(sqrt N), <= 8 rounds), stop at the first verified hit, restart after a failed pass",
        })
    else:
        plan = plan_iterations_v3(policy, N, M_plan, cost_it, n)
        k = plan["k"]
        p = p_real(k)
        p0 = p_ideal(k)
        c = total_circuit_cost(k, cost_it, n)
        ecs = expected_cost_to_success(c, p, floor=V3_P_FLOOR)
        depth = k * depth_it + 2.0
        ok = p > V3_P_FLOOR
        runs = 1.0 / p if ok else inf
        row.update({
            "grover_iterations": k,
            "predicted_success": plan["predicted_success"],
            "success_per_execution": p,
            "circuit_depth": depth,
            "ECS": ecs,
            "expected_oracle_calls": k * runs if k else 0.0,
            "expected_circuit_runs": runs,
        })
        if policy == "retry":
            row.update({
                "ideal_success_true_M": 1.0 if p0 > V3_P_FLOOR else 0.0,
                "success_probability": 1.0 if ok else 0.0,
                "total_resource_cost": ecs,
                "total_cx": k * cx_it * runs if k else 0.0,
                "total_depth": depth * runs,
                "iteration_policy": plan["iteration_policy"] + ", repeated until a verified hit",
            })
        else:
            row.update({
                "ideal_success_true_M": p0,
                "success_probability": p,
                "total_resource_cost": c,
                "total_cx": k * cx_it,
                "total_depth": depth,
                "iteration_policy": plan["iteration_policy"],
            })
    s = float(row["success_probability"])
    c_tot = float(row["total_resource_cost"])
    row["RAQC"] = c_tot / s if s > V3_P_FLOOR else inf
    row["resource_utility"] = s / c_tot if c_tot > 0 and math.isfinite(c_tot) else 0.0
    return row
