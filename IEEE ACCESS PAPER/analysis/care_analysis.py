#!/usr/bin/env python3
"""
Reproducible analysis for the revised CARE-QSearch manuscript.
Pure NumPy; no dataset needed. Run:  python3 care_analysis.py
Outputs (next to this file): grid_exact_vs_asym.csv, noise_table.csv, ordering_example.txt, summary.json

Part A  Eq.(2) (asymptotic k) vs exact optimal k (Boyer-Brassard-Hoyer-Tapp 1998) over the
        paper's own grid N in {8,...,256}, M = 1..N/4  (126 cells).
Part B  Success under a depth-dependent global-depolarising channel.
Part C  Explicit oracle cost model: gate-count invariance and ordering-dependent depth.
"""
import itertools, json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rnd = lambda x: int(math.floor(x + 0.5))          # round half up


def theta(M, N):
    return math.asin(math.sqrt(M / N))


def P(k, M, N):
    return math.sin((2 * k + 1) * theta(M, N)) ** 2


def k_std(M, N):                                   # paper's Eq.(2)
    return max(1, rnd(math.pi / 4 * math.sqrt(N / M)))


def k_opt_formula(M, N):                           # BBHT exact rule
    return max(0, rnd(math.pi / (4 * theta(M, N)) - 0.5))


def k_opt_argmax(M, N):                            # brute-force check, first maximum
    kmax = int(math.ceil(math.pi / (4 * theta(M, N)))) + 2
    ps = [P(k, M, N) for k in range(kmax + 1)]
    return int(np.argmax(ps))


# ---------------------------------------------------------------- Part A
rows = []
for N in (8, 16, 32, 64, 128, 256):
    for M in range(1, N // 4 + 1):
        ks, ko, ka = k_std(M, N), k_opt_formula(M, N), k_opt_argmax(M, N)
        assert ko == ka or abs(P(ko, M, N) - P(ka, M, N)) < 1e-12, (N, M, ko, ka)
        rows.append(dict(N=N, M=M, k_std=ks, k_opt=ko, P_std=P(ks, M, N), P_opt=P(ko, M, N)))
for r in rows:
    r["short"] = r["P_opt"] - r["P_std"]
    r["subopt"] = r["short"] > 1e-9
with open(os.path.join(HERE, "grid_exact_vs_asym.csv"), "w") as f:
    f.write("N,M,k_std,k_opt,P_std,P_opt,shortfall\n")
    for r in rows:
        f.write(f"{r['N']},{r['M']},{r['k_std']},{r['k_opt']},{r['P_std']:.6f},{r['P_opt']:.6f},{r['short']:.6f}\n")
n_cells = len(rows)
sub = [r for r in rows if r["subopt"]]
summary = dict(
    cells=n_cells, suboptimal=len(sub), frac_suboptimal=len(sub) / n_cells,
    mean_shortfall_all=float(np.mean([r["short"] for r in rows])),
    mean_shortfall_given_subopt=float(np.mean([r["short"] for r in sub])),
    max_shortfall=max(r["short"] for r in rows),
    mean_P_std=float(np.mean([r["P_std"] for r in rows])),
    mean_P_opt=float(np.mean([r["P_opt"] for r in rows])),
)
# per-N breakdown
perN = {}
for N in (8, 16, 32, 64, 128, 256):
    rr = [r for r in rows if r["N"] == N]
    perN[N] = dict(cells=len(rr), subopt=sum(r["subopt"] for r in rr),
                   mean_short=float(np.mean([r["short"] for r in rr])),
                   mean_P_std=float(np.mean([r["P_std"] for r in rr])),
                   mean_P_opt=float(np.mean([r["P_opt"] for r in rr])))
summary["per_N"] = perN
spot = {}
for (N, M) in ((16, 3), (32, 7), (64, 16)):
    r = next(r for r in rows if r["N"] == N and r["M"] == M)
    spot[f"N{N}_M{M}"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "subopt"}
summary["spot_cells"] = spot

# Fuse-95 reference-point sensitivity: smallest k with P_k >= 0.95 * ref
def fuse_k(M, N, ref):
    for k in range(0, 4 * N):
        if P(k, M, N) >= 0.95 * ref - 1e-12:
            return k


fz = []
for r in rows:
    M, N = r["M"], r["N"]
    k_a = fuse_k(M, N, r["P_std"])      # reference = Eq.(2) success (paper)
    k_b = fuse_k(M, N, r["P_opt"])      # reference = exact optimum
    fz.append((k_a, k_b, P(k_a, M, N), P(k_b, M, N), r["P_opt"]))
summary["fuse95"] = dict(
    mean_k_vs_std_ref=float(np.mean([a for a, *_ in fz])),
    mean_k_vs_opt_ref=float(np.mean([b for _, b, *_ in fz])),
    mean_P_vs_std_ref=float(np.mean([c for _, _, c, *_ in fz])),
    mean_P_vs_opt_ref=float(np.mean([d for *_, d, _ in fz])),
    mean_Popt=float(np.mean([e for *_, e in fz])),
    cells_where_std_ref_violates_95pct_of_optimum=int(sum(c < 0.95 * e - 1e-12 for _, _, c, _, e in fz)),
)

# ---------------------------------------------------------------- Part B
def P_noisy(k, M, N, D_iter, eps):
    """Global depolarising: each of D_iter layers per iteration keeps the state w.p. (1-eps);
    otherwise the register is maximally mixed (marked mass M/N)."""
    lam = (1 - eps) ** (D_iter * k)
    return lam * P(k, M, N) + (1 - lam) * M / N


noise_rows = []
for D_iter in (60, 120, 250):                   # layers per Grover iteration (oracle + diffusion)
    for eps in (1e-4, 1e-3, 3e-3, 1e-2):        # error per layer
        ps_std, ps_opt, ps_f95, ps_best = [], [], [], []
        for r in rows:
            M, N = r["M"], r["N"]
            kf = fuse_k(M, N, r["P_opt"])
            ps_std.append(P_noisy(r["k_std"], M, N, D_iter, eps))
            ps_opt.append(P_noisy(r["k_opt"], M, N, D_iter, eps))
            ps_f95.append(P_noisy(kf, M, N, D_iter, eps))
            ps_best.append(max(P_noisy(k, M, N, D_iter, eps) for k in range(0, r["k_std"] + 3)))
        noise_rows.append(dict(D=D_iter, eps=eps, std=np.mean(ps_std), opt=np.mean(ps_opt),
                               f95=np.mean(ps_f95), best=np.mean(ps_best)))
with open(os.path.join(HERE, "noise_table.csv"), "w") as f:
    f.write("D_iter,eps,P_k_std,P_k_opt,P_fuse95_exactref,P_best_k\n")
    for r in noise_rows:
        f.write(f"{r['D']},{r['eps']},{r['std']:.4f},{r['opt']:.4f},{r['f95']:.4f},{r['best']:.4f}\n")
summary["noise_rows"] = [{k: float(v) for k, v in r.items()} for r in noise_rows]

# ---------------------------------------------------------------- Part C
# Oracle for K conjunctive predicates.  Predicate j is computed into its own ancilla with
# T_j Toffoli-equivalents and depth d_j, then K-controlled phase, then uncompute (mirror).
#   Regime S (shared index lines): computes serialise -> depth = sum, count = sum.  Order-invariant.
#   Regime F (index fan-out):      computes run in parallel; the K flags are merged by a Toffoli
#                                  ladder (depth tau per rung) -> depth depends on order.
TOF_CX, TOF_DEPTH = 6, 12                          # standard Toffoli -> 6 CX, CX-depth 12 (illustrative)


def oracle_metrics(order, T, d, tau=TOF_DEPTH):
    K = len(order)
    # gate counts (Toffoli-equivalents): compute + uncompute + (K-1) ladder rungs, mirrored, + 1 phase gate
    count = 2 * sum(T[j] for j in order) + 2 * (K - 1)
    depth_S = 2 * sum(d[j] for j in order) + 2 * (K - 1) * tau
    a = d[order[0]]
    for j in order[1:]:
        a = max(a, d[j]) + tau
    depth_F = 2 * a                                 # compute half + mirrored uncompute half
    return count, depth_S, depth_F


def ladder_check():
    rng = np.random.default_rng(0)
    ok = True
    for _ in range(300):
        K = int(rng.integers(2, 6))
        T = list(rng.integers(1, 9, K)); d = list(rng.integers(6, 80, K))
        res = {o: oracle_metrics(o, T, d) for o in itertools.permutations(range(K))}
        cnts = {v[0] for v in res.values()}; dS = {v[1] for v in res.values()}
        best = min(v[2] for v in res.values())
        asc = tuple(sorted(range(K), key=lambda j: d[j]))
        ok = ok and (len(cnts) == 1 and len(dS) == 1 and res[asc][2] == best)
    return bool(ok)


ex_T = {"c1: age in [a,b]": 7, "c2: chol > t": 5, "c3: exang = 1": 2}
ex_d = {"c1: age in [a,b]": 84, "c2: chol > t": 60, "c3: exang = 1": 24}
names = list(ex_T)
T = [ex_T[n] for n in names]; d = [ex_d[n] for n in names]
lines = ["Illustrative three-predicate oracle (unit costs are examples, not benchmark values)",
         "tau = Toffoli-ladder rung depth = %d" % TOF_DEPTH, ""]
lines.append("predicates: " + "; ".join(f"{n} (T={ex_T[n]}, d={ex_d[n]})" for n in names))
lines.append("")
lines.append(f"{'order':<28}{'Toffoli count':>14}{'depth (shared)':>16}{'depth (fan-out)':>17}")
for o in itertools.permutations(range(3)):
    c, dS, dF = oracle_metrics(o, T, d)
    lines.append(f"{'->'.join('c%d' % (j + 1) for j in o):<28}{c:>14}{dS:>16}{dF:>17}")
lines.append("")
lines.append("random-testing proposition (300 random instances, all orderings): " + str(ladder_check()))
open(os.path.join(HERE, "ordering_example.txt"), "w").write("\n".join(lines) + "\n")
summary["ordering_example"] = {"-".join("c%d" % (j + 1) for j in o): oracle_metrics(o, T, d) for o in itertools.permutations(range(3))}
summary["ladder_proposition_verified"] = ladder_check()

json.dump(summary, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k not in ("noise_rows", "per_N", "ordering_example")}, indent=1))
print("\n".join(lines))
