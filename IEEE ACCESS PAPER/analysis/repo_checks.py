#!/usr/bin/env python3
"""Checks computed from the released CARE-QSearch repository (outputs + its own cost functions).
Usage: python3 repo_checks.py /path/to/CARE-QSearch   -> writes repo_checks.json next to this file."""
import sys, json, math, itertools, os
import numpy as np, pandas as pd
REPO = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from src.query_generator import parse_conditions, estimate_predicate_gate_cost, condition_scores, order_conditions
from src.oracle import estimate_oracle_resources
from src.grover import ORDER_FACTORS
out = {}
q = pd.read_csv(f"{REPO}/output/queries/generated_queries.csv")

# 1. independence-product estimate vs true M (full datasets)
rows = []
for _, r in q.iterrows():
    prev = list(json.loads(r["predicate_prevalence"]).values())
    est = r["N"] * float(np.prod(prev))
    rows.append(dict(query=r["query_id"], K=int(r["K"]), N=int(r["N"]), M=int(r["M"]), M_indep=est, ratio=est / r["M"]))
d = pd.DataFrame(rows); d.to_csv(f"{HERE}/indep_vs_true.csv", index=False)
m = d[d.K > 1]
out["indep"] = dict(n_multi=len(m), ratio_median=float(m.ratio.median()), ratio_min=float(m.ratio.min()), ratio_max=float(m.ratio.max()),
                    ratio_mean=float(m.ratio.mean()), rows=d.round(3).to_dict("records"))

# 2. ordering effect under the repo's own predicate cost table (factor = 1)
tau_list = (2, 12)
res = []
for _, r in q.iterrows():
    conds = parse_conditions(r["conditions_json"]); K = len(conds)
    if K < 2: continue
    d_j = {c.label(): estimate_predicate_gate_cost(c, 10.0)["depth"] for c in conds}
    def ladder(order, tau):
        a = d_j[order[0].label()]
        for c in order[1:]: a = max(a, d_j[c.label()]) + tau
        return a
    orders = {"as_written": list(conds)}
    for name in ("care", "cost", "rarity"):
        orders[name] = order_conditions(None, conds, name, 10.0, 1e-9) if False else None
    # CARE/rarity need prevalences: reconstruct from the stored table instead of the data
    prev = json.loads(r["predicate_prevalence"]); G = {c.label(): estimate_predicate_gate_cost(c, 10.0)["G"] for c in conds}
    rar = {c.label(): -math.log(prev[c.label()] + 1e-9) for c in conds}
    orders["care"] = sorted(conds, key=lambda c: (rar[c.label()] / (G[c.label()] + 1e-9), c.label()), reverse=True)
    orders["cost"] = sorted(conds, key=lambda c: G[c.label()])
    orders["rarity"] = sorted(conds, key=lambda c: rar[c.label()], reverse=True)
    orders["asc_depth"] = sorted(conds, key=lambda c: d_j[c.label()])
    base = {nm: estimate_oracle_resources(int(r["N"]) if False else 64, o, 10.0, 1.0) for nm, o in orders.items()}
    inv = len({(v["oracle_depth"], v["CX_count"]) for v in base.values()}) == 1
    for tau in tau_list:
        full = 2 * ladder(orders["as_written"], tau)
        row = dict(query=r["query_id"], K=K, tau=tau, invariant_count_depth_in_repo_model=inv, depth_as_written=full)
        for nm in ("care", "cost", "rarity", "asc_depth"):
            row[f"red_{nm}"] = 1 - 2 * ladder(orders[nm], tau) / full
        res.append(row)
rr = pd.DataFrame(res); rr.to_csv(f"{HERE}/ordering_effect_repo_costs.csv", index=False)
out["ordering"] = dict(all_invariant=bool(rr.invariant_count_depth_in_repo_model.all()),
    mean_reduction={f"tau{t}": {k: float(rr[rr.tau == t][f"red_{k}"].mean()) for k in ("care", "cost", "rarity", "asc_depth")} for t in tau_list},
    n_queries=int((rr.tau == 12).sum()),
    n_with_gain_care_tau12=int(((rr.tau == 12) & (rr.red_care > 1e-9)).sum()),
    n_with_gain_ascdepth_tau12=int(((rr.tau == 12) & (rr.red_asc_depth > 1e-9)).sum()))
out["order_factors"] = ORDER_FACTORS

# 3. ordering ablation from the repo's aggregate table (weighted by runs)
t = pd.read_excel(f"{REPO}/output/tables/excel/table10_full_ablation.xlsx")
def wavg(g, col): return float(np.average(g[col], weights=g["runs"]))
ab = []
for meth, g in t.groupby("method"):
    ab.append(dict(method=meth, runs=int(g.runs.sum()), success=wavg(g, "success_probability_mean"), depth=wavg(g, "oracle_depth_mean"),
                   CX=wavg(g, "CX_count_mean"), total_cost=wavg(g, "total_resource_cost_mean"), utility=wavg(g, "resource_utility_mean")))
ab = pd.DataFrame(ab).set_index("method"); ab.to_csv(f"{HERE}/ablation_from_repo.csv")
out["ablation"] = ab.round(4).reset_index().to_dict("records")
if "M_mean" in t.columns:
    out["M_mean_cols"] = True

# 4. real benchmark query prevalences vs exact-k (grid rule actually coded: floor)
def P(k, M, N): return math.sin((2 * k + 1) * math.asin(math.sqrt(M / N))) ** 2
k_code = lambda M, N: max(0, int(math.floor(math.pi / 4 * math.sqrt(N / M))))
k_opt = lambda M, N: max(0, int(math.floor(math.pi / (4 * math.asin(math.sqrt(M / N))) - 0.5 + 0.5)))
cells = [(N, M) for N in (8, 16, 32, 64, 128, 256) for M in range(1, N // 4 + 1)]
sh = [P(k_opt(M, N), M, N) - P(k_code(M, N), M, N) for N, M in cells]
out["floor_rule_grid"] = dict(cells=len(cells), subopt=int(sum(s > 1e-9 for s in sh)), frac=float(np.mean([s > 1e-9 for s in sh])),
    mean_short=float(np.mean(sh)), mean_short_given=float(np.mean([s for s in sh if s > 1e-9])),
    mean_P_code=float(np.mean([P(k_code(M, N), M, N) for N, M in cells])), mean_P_opt=float(np.mean([P(k_opt(M, N), M, N) for N, M in cells])),
    n_k0=int(sum(k_code(M, N) == 0 for N, M in cells)))
json.dump(out, open(f"{HERE}/repo_checks.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k not in ("ablation",)}, indent=1, default=float)[:6000])
print(ab.round(3).to_string())
