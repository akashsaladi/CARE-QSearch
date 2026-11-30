#!/usr/bin/env python3
"""CARE-Fuse-95 planned with (a) the empirical joint selectivity (benchmark code, M_hat = M) and
(b) the independence product M_hat = N * prod_j s_j, evaluated at the TRUE marked count M (clean/ideal success).
Uses the CARE-QSearch repository's own subset construction, cost model and Fuse-95 chooser.

  python3 fuse95_independence_run.py REPO_DIR DATASET [CSV]
    DATASET = cleveland | statlog.  Without CSV the repository's data_loader files are used
    (heart+disease/processed.cleveland.data, statlog+heart/heart.dat).  CSV = 13 feature columns by name.
"""
import sys, json, math, os
import numpy as np, pandas as pd
REPO, DATASET = sys.argv[1], sys.argv[2]
CSV = sys.argv[3] if len(sys.argv) > 3 else None
sys.path.insert(0, REPO)
from src.config import SEEDS_FULL, N_FULL, ExperimentConfig
from src.query_generator import parse_conditions, evaluate_condition
from src.oracle import estimate_oracle_resources, marked_indices
from src.metrics import grover_success_probability as P, optimal_iterations
from src.grover import _total_search_resource_cost, choose_success_constrained_fuse_iterations
from src.run_experiments import subset_df
cfg = ExperimentConfig(mode="full"); ALPHA = cfg.alpha_2q
if CSV:
    df = pd.read_csv(CSV)
else:
    from src.data_loader import load_all
    df = load_all()[DATASET]
q = pd.read_csv(f"{REPO}/output/queries/generated_queries.csv"); q = q[q.dataset == DATASET]
rows = []
for _, r in q.iterrows():
    conds = parse_conditions(r["conditions_json"]); K = len(conds)
    glob = marked_indices(df, conds)
    for seed in SEEDS_FULL:
        for N in N_FULL:
            req = set(np.random.default_rng(seed + len(r["query_id"])).choice(
                sorted(glob), size=min(len(glob), max(1, min(3, N // 8))), replace=False))
            sub = subset_df(df, N, seed + K * 100, req)
            if sub is None: continue
            M = len(marked_indices(sub, conds))
            if M <= 0 or M >= N: continue
            s_j = [float(evaluate_condition(sub, c).mean()) for c in conds]
            m_joint = M                                   # benchmark: round(N * M/N), clipped
            m_ind = int(min(N - 1, max(1, round(N * float(np.prod(s_j))))))
            res_c = estimate_oracle_resources(N, conds, ALPHA, 0.84)
            res_s = estimate_oracle_resources(N, conds, ALPHA, 1.0)
            k_std = optimal_iterations(N, M); p_std = P(N, M, k_std); c_std = _total_search_resource_cost(k_std, res_s, ALPHA)
            for name, mh in (("joint", m_joint), ("independence", m_ind)):
                ch = choose_success_constrained_fuse_iterations(N, max(1, min(N - 1, mh)), res_c, ALPHA)
                k = ch["iterations"]; p = P(N, M, k)
                rows.append(dict(dataset=DATASET, query=r["query_id"], K=K, seed=seed, N=N, M=M, M_hat=mh, estimator=name,
                                 k_std=k_std, k=k, P_std=p_std, P=p, retained=bool(p >= 0.95 * p_std - 1e-12),
                                 shortfall=max(0.0, 0.95 * p_std - p), cost=ch["total_resource_cost"], cost_std=c_std))
d = pd.DataFrame(rows)
here = os.path.dirname(os.path.abspath(__file__)); tag = "csv" if CSV else "repo_files"
d.to_csv(f"{here}/fuse95_independence_cells_{DATASET}_{tag}.csv", index=False)
def summ(g):
    v = g[~g.retained]
    return pd.Series(dict(cells=len(g), mean_M=g.M.mean(), mean_Mhat_over_M=(g.M_hat / g.M).mean(), mean_k=g.k.mean(), mean_k_std=g.k_std.mean(),
        retention_rate=g.retained.mean(), mean_shortfall_given_violation=v.shortfall.mean() if len(v) else 0.0,
        max_shortfall=g.shortfall.max(), mean_P=g.P.mean(), mean_P_std=g.P_std.mean(), mean_cost_ratio=(g.cost / g.cost_std).mean()))
s = d.groupby("estimator").apply(summ); sK = d.groupby(["estimator", d.K.clip(upper=3)]).apply(summ)
out = dict(overall=s.round(4).to_dict("index"), by_K=sK.round(4).reset_index().to_dict("records"))
json.dump(out, open(f"{here}/fuse95_independence_{DATASET}_{tag}.json", "w"), indent=1, default=float)
pd.set_option("display.width", 220); print(s.round(4).T); print(sK.round(3)[["cells", "mean_Mhat_over_M", "mean_k", "mean_k_std", "retention_rate", "max_shortfall", "mean_cost_ratio"]])
