"""Planning Grover search when the marked count M is not known.

Support code for analysis/unknown_m_study.py.  It provides

* estimators of M: attribute independence, relation (whole-table) statistics,
  classical sampling of ceil(sqrt N) records with a Beta(1/2, 1/2) posterior,
  and quantum counting (Brassard, Hoyer and Tapp) with the exact outcome law of
  phase estimation on the Grover iterate;
* iteration rules planned from an estimate: the standard rule, Fuse-95, the
  minimum expected-cost rule and a max-min robust rule over an interval for M;
* plans that need no estimate: the BBHT schedule with early stopping (the
  benchmark's bounded version and the original unbounded one) and the
  fixed-point search of Yoder, Low and Chuang (PRL 113, 210501, 2014);
* exact expected cost to the first verified hit (ECS) under the global
  depolarising model of the shared specification;
* Qiskit builders for the extra circuits these plans need (controlled Grover
  iterations for counting, generalised fixed-point iterates, a small counting
  circuit used to check the outcome law).

Every probability is exact: random estimates are averaged over their exact
sampling distributions rather than simulated.

Cost units (per verified run of a circuit with k iterations):
  q   oracle calls: every Grover iterate (plain, generalised or controlled) is one
      call and every classical record check (verification or sampling) is one call,
      so a run costs k + 1;
  c   compiled model-B weighted cost (n1q + 10 CX): k C_it + 2n for the circuit plus
      C_check for the classical verification, with C_check = C_oracle (one compiled
      oracle call); sampling checks are priced the same way;
  c0  the specification's C_total(k) = k C_it + 2n with classical checks unpriced.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy import stats

ALPHA = 10.0            # weight of a CX gate in the weighted cost C = n1q + ALPHA * CX
JEFFREYS = (0.5, 0.5)   # Beta prior on the marked fraction
LEVEL = 0.90            # coverage of credible and calibrated intervals
FP95_DELTA = math.sqrt(0.05)  # fixed-point sequence with guaranteed success >= 0.95
P_FLOOR = 1e-12         # success below this counts as zero (ECS infinite)


# ---------------------------------------------------------------------------
# Grover success probability and iteration rules
# ---------------------------------------------------------------------------

def grover_p(k, M, N):
    """sin^2((2k+1) theta), theta = asin(sqrt(M/N)); broadcasts over k and M."""
    th = np.arcsin(np.sqrt(np.asarray(M, dtype=float) / N))
    return np.sin((2 * np.asarray(k, dtype=float) + 1) * th) ** 2


def k_std(M, N) -> int:
    """Benchmark 'standard' rule floor(pi/4 sqrt(N/M))."""
    return int(math.floor(math.pi / 4 * math.sqrt(N / M)))


def k_opt(M, N) -> int:
    """Exact optimum round(pi/(4 theta) - 1/2) (Boyer et al.)."""
    th = math.asin(math.sqrt(M / N))
    return max(0, int(round(math.pi / (4 * th) - 0.5)))


def k_cap(N: int) -> int:
    """Largest iteration count any planner considers (one full period for M = 1)."""
    return int(math.ceil(math.pi / 2 * math.sqrt(N))) + 1


# ---------------------------------------------------------------------------
# Noise model (shared specification)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NoiseRegime:
    name: str
    p2: float
    pro: float
    p1: float | None = None

    @property
    def p1_eff(self) -> float:
        return self.p2 / 10.0 if self.p1 is None else self.p1

    def lam(self, cx: float, oneq: float) -> float:
        """Per-step survival lambda = (1-p2)^CX (1-p1)^oneq."""
        return float((1.0 - self.p2) ** cx * (1.0 - self.p1_eff) ** oneq)

    def readout(self, nq: int) -> float:
        """Probability that nq qubits are all read correctly, (1 - pro)^nq."""
        return float((1.0 - self.pro) ** nq)


REGIMES = (
    NoiseRegime("clean", 0.0, 0.0),
    NoiseRegime("low", 1e-5, 0.005),
    NoiseRegime("medium", 1e-4, 0.01),
)


def realised(p_ideal, steps, f, lam, c_ro):
    """P = c_ro [lam^steps P_ideal + (1 - lam^steps) f] + (1 - c_ro) f  (f = M/N)."""
    lk = np.power(lam, np.asarray(steps, dtype=float))
    return c_ro * (lk * p_ideal + (1.0 - lk) * f) + (1.0 - c_ro) * f


# ---------------------------------------------------------------------------
# Estimators of M
# ---------------------------------------------------------------------------

def clip_round(x, N: int) -> int:
    """clip(round(x), 1, N - 1) with Python rounding (as in the benchmark code)."""
    return int(min(N - 1, max(1, round(float(x)))))


def m_independence_raw(prevalences: Sequence[float], N: int) -> float:
    """N prod_j s_j with s_j the prevalence of predicate j on the searched records."""
    return float(N * np.prod(np.asarray(prevalences, dtype=float)))


def m_relation_raw(M_full: int, N_full: int, N: int) -> float:
    """N times the joint selectivity of the conjunction on the whole relation."""
    return float(N * M_full / N_full)


def forced_matches(N: int, M_full: int) -> int:
    """Matches the benchmark forces into every subset (src/cells.py)."""
    return int(min(M_full, max(1, min(3, N // 8))))


def expected_m_under_construction(N: int, M_full: int, N_full: int) -> float:
    """E[M] under the benchmark's subset construction: r forced matches plus N - r draws
    without replacement from the other N_full - r records (M_full - r of them match)."""
    r = forced_matches(N, M_full)
    return float(r + (N - r) * (M_full - r) / (N_full - r))


def interval_from_fractions(f_lo: float, f_hi: float, N: int) -> tuple[int, int]:
    """Integer interval [floor(N f_lo), ceil(N f_hi)] clipped to 1..N-1."""
    lo = int(max(1, min(N - 1, math.floor(N * f_lo + 1e-12))))
    hi = int(max(1, min(N - 1, math.ceil(N * f_hi - 1e-12))))
    return lo, max(lo, hi)


def factor_interval(m_hat: int, kappa: float, N: int) -> tuple[int, int]:
    """[M_hat / kappa, M_hat * kappa] rounded outwards and clipped to 1..N-1."""
    lo = int(max(1, min(N - 1, math.floor(m_hat / kappa + 1e-9))))
    hi = int(max(1, min(N - 1, math.ceil(m_hat * kappa - 1e-9))))
    return lo, max(lo, hi)


# --- classical sampling -----------------------------------------------------

def sample_size(N: int) -> int:
    return int(math.ceil(math.sqrt(N)))


def sampling_pmf(N: int, M: int, m: int):
    """Hypergeometric law of the number of matches X among m records drawn without replacement."""
    x = np.arange(m + 1)
    return x, stats.hypergeom.pmf(x, N, M, m)


def beta_posterior(x, m, prior=JEFFREYS):
    return prior[0] + np.asarray(x, dtype=float), prior[1] + m - np.asarray(x, dtype=float)


def sampling_point(x: int, m: int, N: int) -> int:
    """Posterior median of the marked fraction times N, clipped and rounded."""
    a, b = beta_posterior(x, m)
    return clip_round(N * float(stats.beta.median(a, b)), N)


def sampling_interval(x: int, m: int, N: int, level: float = LEVEL) -> tuple[int, int]:
    """Central credible interval of the Beta posterior, as marked counts."""
    a, b = beta_posterior(x, m)
    q = stats.beta.ppf([(1 - level) / 2, (1 + level) / 2], a, b)
    return interval_from_fractions(float(q[0]), float(q[1]), N)


def sampling_no_hit_checks(N: int, M: int, m: int) -> tuple[float, float]:
    """Sequential sampling without replacement that stops at the first match.
    Returns (expected number of checks, probability that none of the m records matches)."""
    surv = 1.0
    expected = 0.0
    for i in range(m):
        expected += surv                       # check i+1 happens if the first i missed
        surv *= max(0.0, (N - M - i) / (N - i))
    return float(expected), float(surv)


# --- quantum counting -------------------------------------------------------

def fejer(d, T: int):
    """|T^-1 sum_{x<T} exp(2 pi i x d)|^2 = sin^2(pi T d) / (T^2 sin^2(pi d))."""
    d = np.asarray(d, dtype=float)
    d = d - np.round(d)
    s = np.sin(np.pi * d)
    out = np.ones_like(d)
    nz = np.abs(s) > 1e-13
    out[nz] = (np.sin(np.pi * T * d[nz]) / (T * s[nz])) ** 2
    return out


def counting_pmf(f, t: int):
    """Exact outcome law of quantum counting with t precision qubits.

    Phase estimation of the Grover iterate G (eigenvalues exp(+-2 i theta),
    sin^2 theta = f) on the uniform state, which has weight 1/2 on each of the two
    eigenvectors: P(y) = [F(theta/pi - y/T) + F(-theta/pi - y/T)] / 2 with
    T = 2^t and F the Fejer kernel.  ``f`` may be an array; returns shape (len(f), T).
    """
    T = 2 ** t
    f = np.atleast_1d(np.asarray(f, dtype=float))
    om = (np.arcsin(np.sqrt(f)) / np.pi)[:, None]
    y = (np.arange(T) / T)[None, :]
    return 0.5 * (fejer(om - y, T) + fejer(-om - y, T))


def counting_noisy_pmf(f, t: int, Lam: float, c_ro_t: float):
    """Counting law under global depolarisation Lam of the controlled iterations and
    readout survival c_ro_t of the t counting qubits (a failure gives a uniform outcome)."""
    T = 2 ** t
    return c_ro_t * (Lam * counting_pmf(f, t) + (1.0 - Lam) / T) + (1.0 - c_ro_t) / T


def counting_point(y, t: int, N: int) -> np.ndarray:
    """BHT estimate N sin^2(pi y / T), clipped and rounded to 1..N-1."""
    T = 2 ** t
    raw = N * np.sin(np.pi * np.asarray(y, dtype=float) / T) ** 2
    return np.array([clip_round(v, N) for v in np.atleast_1d(raw)], dtype=int)


def posterior_intervals(N: int, lik: np.ndarray, level: float = LEVEL, prior=JEFFREYS):
    """Central credible interval of M' in 1..N-1 for every column y of ``lik`` (shape (N-1, T)),
    with the Jeffreys prior on M'/N restricted to the grid."""
    Mg = np.arange(1, N)
    fg = Mg / N
    w = fg ** (prior[0] - 1.0) * (1.0 - fg) ** (prior[1] - 1.0)
    post = w[:, None] * lik
    post = post / post.sum(axis=0, keepdims=True)
    cdf = np.cumsum(post, axis=0)
    lo = Mg[np.argmax(cdf >= (1 - level) / 2 - 1e-12, axis=0)]
    hi = Mg[np.argmax(cdf >= (1 + level) / 2 - 1e-12, axis=0)]
    return lo, np.maximum(lo, hi)


# ---------------------------------------------------------------------------
# Fixed-point amplitude amplification (Yoder, Low and Chuang 2014)
# ---------------------------------------------------------------------------

def cheb_T(L, x):
    """Chebyshev polynomial of the first kind T_L(x) for real x >= -1 (and x < -1 with integer L)."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    inside = np.abs(x) <= 1.0
    out[inside] = np.cos(L * np.arccos(x[inside]))
    big = x > 1.0
    out[big] = np.cosh(L * np.arccosh(x[big]))
    neg = x < -1.0
    if np.any(neg):
        out[neg] = (-1.0) ** int(L) * np.cosh(L * np.arccosh(-x[neg]))
    return out


def ylc_gamma(L: int, delta: float) -> float:
    """gamma with gamma^{-1} = T_{1/L}(1/delta)."""
    return float(1.0 / math.cosh(math.acosh(1.0 / delta) / L))


def ylc_w(L: int, delta: float) -> float:
    """Smallest marked fraction with guaranteed success >= 1 - delta^2: w = 1 - gamma^2."""
    return 1.0 - ylc_gamma(L, delta) ** 2


def ylc_delta_for(L, w: float):
    """Smallest delta for which a length-L sequence guarantees 1 - delta^2 on [w, 1]:
    delta_L = 1 / T_L(1 / sqrt(1 - w)) (L may be an array of odd lengths)."""
    a = math.acosh(1.0 / math.sqrt(1.0 - w))
    return 1.0 / np.cosh(np.asarray(L, dtype=float) * a)


def ylc_min_length(w: float, delta: float) -> int:
    """Smallest odd L whose guarantee region [w_L(delta), 1] contains [w, 1]."""
    a = math.acosh(1.0 / math.sqrt(1.0 - w))
    L = max(1, int(math.ceil(math.acosh(1.0 / delta) / a - 1e-12)))
    if L % 2 == 0:
        L += 1
    while ylc_w(L, delta) > w + 1e-15:   # guard against rounding at the boundary
        L += 2
    return L


def ylc_phases(L: int, delta: float) -> tuple[np.ndarray, np.ndarray]:
    """Phases (alpha_j, beta_j), j = 1..l, l = (L-1)/2:
    alpha_j = -beta_{l-j+1} = 2 arccot(tan(2 pi j / L) sqrt(1 - gamma^2))."""
    if L % 2 != 1:
        raise ValueError("L must be odd")
    l = (L - 1) // 2
    g = ylc_gamma(L, delta)
    s = math.sqrt(max(0.0, 1.0 - g * g))
    j = np.arange(1, l + 1)
    alpha = 2.0 * np.arctan2(1.0, np.tan(2.0 * np.pi * j / L) * s)  # arccot(x) = atan2(1, x)
    beta = -alpha[::-1]
    return alpha, beta


def ylc_success(L: int, delta: float, f):
    """Closed form P_L(f) = 1 - delta^2 T_L(T_{1/L}(1/delta) sqrt(1 - f))^2."""
    x = math.cosh(math.acosh(1.0 / delta) / L) * np.sqrt(1.0 - np.asarray(f, dtype=float))
    return 1.0 - delta ** 2 * cheb_T(L, np.atleast_1d(x)) ** 2


def ylc_simulate(L: int, delta: float, f):
    """Success probability of the exact phase sequence, simulated on the invariant plane.

    Basis (|unmarked>, |marked>), |s> = (sqrt(1-f), sqrt f); S_t(beta) multiplies the
    marked amplitude by e^{i beta}; S_s(alpha) = 1 - (1 - e^{-i alpha}) |s><s|;
    G(alpha, beta) = -S_s(alpha) S_t(beta), applied for j = 1..l in that order.
    Vectorised over ``f``.
    """
    alpha, beta = ylc_phases(L, delta)
    f = np.atleast_1d(np.asarray(f, dtype=float))
    s0, s1 = np.sqrt(1.0 - f), np.sqrt(f)
    p0, p1 = s0.astype(complex), s1.astype(complex)
    for a, b in zip(alpha, beta):
        p1 = p1 * np.exp(1j * b)
        c = (1.0 - np.exp(-1j * a)) * (s0 * p0 + s1 * p1)
        p0, p1 = -(p0 - c * s0), -(p1 - c * s1)
    return np.abs(p1) ** 2


def ylc_simulate_full(N: int, marked: Sequence[int], L: int, delta: float) -> float:
    """Same sequence on the full N-dimensional space (independent check of the plane reduction)."""
    alpha, beta = ylc_phases(L, delta)
    s = np.full(N, 1.0 / math.sqrt(N), dtype=complex)
    mask = np.zeros(N, dtype=bool)
    mask[list(marked)] = True
    psi = s.copy()
    for a, b in zip(alpha, beta):
        psi = np.where(mask, np.exp(1j * b) * psi, psi)
        psi = -(psi - (1.0 - np.exp(-1j * a)) * s * np.vdot(s, psi))
    return float(np.sum(np.abs(psi[mask]) ** 2))


def ylc_max_L(w: float, delta_min: float = 1e-3) -> int:
    """Odd L beyond which the guarantee on [w, 1] exceeds 1 - delta_min^2."""
    a = math.acosh(1.0 / math.sqrt(1.0 - w))
    L = int(math.ceil(math.acosh(1.0 / delta_min) / a))
    return L if L % 2 else L + 1


# ---------------------------------------------------------------------------
# Schedules: BBHT
# ---------------------------------------------------------------------------

def bbht_bounds(N: int, growth: float = 1.2, max_rounds: int = 8) -> list[int]:
    """Bounds u_r of src.metrics.bbht_schedule: round r draws k uniformly from {0..u_r - 1}."""
    max_m = max(1, int(math.ceil(math.sqrt(N))))
    m = 1
    ups: list[int] = []
    for _ in range(max_rounds):
        upper = max(1, min(max_m, int(math.ceil(m))))
        ups.append(upper)
        if upper >= max_m:
            break
        m = min(max_m, math.ceil(growth * upper))
    return ups


def bbht_original_bounds(N: int, lam: float = 6.0 / 5.0) -> tuple[list[int], int]:
    """Original BBHT (Boyer et al. 1998, Theorem 3): m <- min(lam m, sqrt N), k uniform on the
    integers below m, no round limit.  Returns the bounds ceil(m) before m reaches sqrt N and
    the steady-state bound ceil(sqrt N)."""
    cap = math.sqrt(N)
    m = 1.0
    pre: list[int] = []
    while m < cap - 1e-12:
        pre.append(int(math.ceil(m - 1e-12)))
        m = min(lam * m, cap)
    return pre, int(math.ceil(cap - 1e-12))


def schedule_ecs(c_bar: np.ndarray, p_bar: np.ndarray) -> tuple[float, float, float]:
    """Rounds with mean cost c_bar[r] and mean success p_bar[r], stopping at the first hit and
    restarting after a failed pass.  Returns (ECS, pass success, expected rounds per hit)."""
    surv = np.concatenate([[1.0], np.cumprod(1.0 - p_bar)[:-1]])
    ec = float(np.sum(c_bar * surv))
    pc = float(1.0 - np.prod(1.0 - p_bar))
    rounds = float(np.sum(surv))
    if pc <= P_FLOOR:
        return math.inf, pc, math.inf
    return ec / pc, pc, rounds / pc


# ---------------------------------------------------------------------------
# Per-cell planner and evaluator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CellCosts:
    """Compiled model-B costs of one cell (weighted cost = n1q + 10 CX)."""
    N: int
    M: int
    K: int
    C_oracle: float          # one oracle call (price of a classical record check in unit c)
    C_it: float              # oracle + diffusion
    cx_it: float
    oneq_it: float
    C_ylc: float             # generalised iterate S_s(alpha) S_t(beta)
    cx_ylc: float
    oneq_ylc: float
    C_cg: float              # controlled Grover iterate (for counting)
    cx_cg: float
    oneq_cg: float
    iqft: dict               # t -> weighted cost of the inverse QFT on t qubits


class CellModel:
    """One benchmark cell in one noise regime: plans for every point estimate and interval,
    and exact evaluation at the true marked count."""

    def __init__(self, costs: CellCosts, regime: NoiseRegime):
        self.cc = costs
        self.regime = regime
        N, M = costs.N, costs.M
        self.N, self.M, self.K = N, M, costs.K
        self.n = int(round(math.log2(N)))
        self.f = M / N
        self.lam = regime.lam(costs.cx_it, costs.oneq_it)
        self.lam_ylc = regime.lam(costs.cx_ylc, costs.oneq_ylc)
        self.lam_cg = regime.lam(costs.cx_cg, costs.oneq_cg)
        self.c_ro = regime.readout(self.n)
        self.ks = np.arange(k_cap(N) + 1)
        # cost of one verified run with k iterations, in each unit
        self.run_cost = {
            "q": self.ks + 1.0,
            "c": self.ks * costs.C_it + 2.0 * self.n + costs.C_oracle,
            "c0": self.ks * costs.C_it + 2.0 * self.n,
        }
        self.p_true = self._p_realised(M)
        self.k_std_true = k_std(M, N)
        self.p_baseline = float(self.p_true[self.k_std_true])
        self._cache: dict = {}
        self._tables()

    # success of k iterations (all k) if the marked count were Mh, noise included
    def _p_realised(self, Mh):
        return realised(grover_p(self.ks, Mh, self.N), self.ks, Mh / self.N, self.lam, self.c_ro)

    def _tables(self) -> None:
        """Plans for every possible point estimate Mh = 1..N-1."""
        N = self.N
        Mg = np.arange(1, N)
        P0 = grover_p(self.ks[:, None], Mg[None, :], N)                    # noiseless
        Pn = realised(P0, self.ks[:, None], Mg[None, :] / N, self.lam, self.c_ro)
        self.Pn_grid = Pn
        self.kstd_by = np.array([k_std(m, N) for m in Mg])
        tgt = 0.95 * P0[self.kstd_by, np.arange(N - 1)]
        self.kf95_by = np.argmax(P0 >= tgt[None, :], axis=0)                # cost increases with k
        obj = self.run_cost["c"][:, None] / np.maximum(Pn, 1e-300)
        self.kmin_by = np.argmin(obj, axis=0)                               # minimum ECS (unit c)

    # --- planners ---------------------------------------------------------
    def plan_point(self, planner: str, Mh: int) -> int:
        i = int(Mh) - 1
        if planner == "std":
            return int(self.kstd_by[i])
        if planner == "f95":
            return int(self.kf95_by[i])
        if planner == "minecs":
            return int(self.kmin_by[i])
        raise ValueError(planner)

    def plan_robust(self, lo: int, hi: int) -> int:
        """k maximising the worst-case realised success over M' in [lo, hi] (smallest such k)."""
        key = ("rob", lo, hi)
        if key not in self._cache:
            worst = self.Pn_grid[:, lo - 1:hi].min(axis=1)
            self._cache[key] = int(np.argmax(worst >= worst.max() - 1e-12))
        return self._cache[key]

    def plan_fp_ecs(self, lo: int) -> tuple[int, float]:
        """Fixed-point length L (delta = delta_L(w)) minimising the guaranteed ECS (unit c)
        over all marked fractions f >= w = lo / N."""
        key = ("fpE", lo)
        if key not in self._cache:
            w = lo / self.N
            Ls = np.arange(1, ylc_max_L(w) + 1, 2)
            d = ylc_delta_for(Ls, w)
            ls = (Ls - 1) // 2
            pg = realised(1.0 - d ** 2, ls, w, self.lam_ylc, self.c_ro)
            cost = ls * self.cc.C_ylc + 2.0 * self.n + self.cc.C_oracle
            i = int(np.argmin(cost / np.maximum(pg, 1e-300)))
            self._cache[key] = (int(Ls[i]), float(d[i]))
        return self._cache[key]

    def plan_fp95(self, lo: int) -> tuple[int, float]:
        """Shortest fixed-point sequence guaranteeing success >= 0.95 for all f >= lo / N."""
        key = ("fp95", lo)
        if key not in self._cache:
            self._cache[key] = (ylc_min_length(lo / self.N, FP95_DELTA), FP95_DELTA)
        return self._cache[key]

    # --- evaluation at the true M -----------------------------------------
    def _metrics(self, p: float, it: float, C_iter: float) -> dict:
        if p <= P_FLOOR:
            inf = math.inf
            return {"success": p, "retained": 0.0, "ecs_q": inf, "ecs_c": inf, "ecs_c0": inf,
                    "checks": inf, "calls": inf}
        return {"success": p, "retained": float(p >= 0.95 * self.p_baseline - 1e-12),
                "ecs_q": (it + 1.0) / p,
                "ecs_c": (it * C_iter + 2.0 * self.n + self.cc.C_oracle) / p,
                "ecs_c0": (it * C_iter + 2.0 * self.n) / p,
                "checks": 1.0 / p, "calls": it / p}

    def eval_k(self, k: int) -> dict:
        return self._metrics(float(self.p_true[k]), float(k), self.cc.C_it)

    def eval_ylc(self, L: int, delta: float) -> dict:
        l = (L - 1) // 2
        p_ideal = float(ylc_success(L, delta, self.f)[0])
        p = float(realised(p_ideal, l, self.f, self.lam_ylc, self.c_ro))
        return self._metrics(p, float(l), self.cc.C_ylc)

    def eval_bbht(self) -> dict:
        """Benchmark schedule (src.metrics.bbht_schedule), early stopping, restart after a failed pass."""
        ups = bbht_bounds(self.N)
        p_bar = np.array([self.p_true[:u].mean() for u in ups])
        out = {}
        for unit in ("q", "c", "c0"):
            c_bar = np.array([self.run_cost[unit][:u].mean() for u in ups])
            out[f"ecs_{unit}"], pc, rounds = schedule_ecs(c_bar, p_bar)
        k_bar = np.array([self.ks[:u].mean() for u in ups])
        calls, _, _ = schedule_ecs(k_bar, p_bar)
        out.update({"success": pc, "retained": math.nan, "checks": rounds, "calls": calls})
        return out

    def eval_bbht_original(self) -> dict:
        """Boyer et al. Theorem 3 schedule: no round limit, bound frozen at ceil(sqrt N)."""
        pre, ucap = bbht_original_bounds(self.N)
        p_pre = np.array([self.p_true[:u].mean() for u in pre])
        p_cap = float(self.p_true[:ucap].mean())
        surv = np.concatenate([[1.0], np.cumprod(1.0 - p_pre)]) if len(pre) else np.array([1.0])
        out = {"success": math.nan, "retained": math.nan}

        def tail(vals_pre, val_cap):
            return float(np.sum(vals_pre * surv[:-1]) + surv[-1] * val_cap / p_cap)

        for unit in ("q", "c", "c0"):
            c_pre = np.array([self.run_cost[unit][:u].mean() for u in pre])
            out[f"ecs_{unit}"] = tail(c_pre, float(self.run_cost[unit][:ucap].mean()))
        out["checks"] = tail(np.ones(len(pre)), 1.0)
        out["calls"] = tail(np.array([self.ks[:u].mean() for u in pre]), float(self.ks[:ucap].mean()))
        return out

    # --- references with the true M ---------------------------------------
    def oracle_optimum(self) -> dict:
        """Minimum ECS over k with the true M, separately in units q and c; c0 at the c-optimal k."""
        p = np.maximum(self.p_true, 1e-300)
        kq = int(np.argmin(self.run_cost["q"] / p))
        kc = int(np.argmin(self.run_cost["c"] / p))
        return {"k_q": kq, "k_c": kc,
                "ecs_q": float(self.run_cost["q"][kq] / p[kq]),
                "ecs_c": float(self.run_cost["c"][kc] / p[kc]),
                "ecs_c0": float(self.run_cost["c0"][kc] / p[kc]),
                "k_c0_unconstrained": int(np.argmin(self.run_cost["c0"] / p))}


METRIC_KEYS = ("success", "retained", "ecs_q", "ecs_c", "ecs_c0", "checks", "calls")


def mix(rows: Sequence[dict], weights, extra_q: float = 0.0, extra_c: float = 0.0,
        extra_c0: float = 0.0, extra_checks: float = 0.0, extra_calls: float = 0.0) -> dict:
    """Average plan outcomes over a random estimate and add the estimation cost.

    Outcomes with zero probability are dropped so that an impossible outcome with an
    infinite ECS does not produce 0 * inf.
    """
    w = np.asarray(weights, dtype=float)
    keep = w > 0
    w = w[keep] / w[keep].sum()
    rows = [r for r, k in zip(rows, keep) if k]
    out = {}
    for key in METRIC_KEYS:
        v = np.array([r[key] for r in rows], dtype=float)
        if np.all(np.isnan(v)):
            out[key] = math.nan
        elif np.any(np.isinf(v)):
            out[key] = math.inf
        else:
            out[key] = float(np.sum(w * v))
    out["ecs_q"] += extra_q
    out["ecs_c"] += extra_c
    out["ecs_c0"] += extra_c0
    out["checks"] += extra_checks
    out["calls"] += extra_calls
    return out


# ---------------------------------------------------------------------------
# Compiled circuits (Qiskit); imported lazily
# ---------------------------------------------------------------------------

def _mark_core(qc, ctrl, targets) -> None:
    """Multi-controlled Z on ``ctrl + targets`` (ctrl may be empty), as src.circuits builds it."""
    qs = list(ctrl) + list(targets)
    if len(qs) == 1:
        qc.z(qs[0])
    elif len(qs) == 2:
        qc.cz(qs[0], qs[1])
    else:
        qc.h(qs[-1])
        qc.mcx(qs[:-1], qs[-1])
        qc.h(qs[-1])


def _mcphase(qc, angle: float, qubits) -> None:
    qs = list(qubits)
    if len(qs) == 1:
        qc.p(angle, qs[0])
    else:
        qc.mcp(angle, qs[:-1], qs[-1])


def grover_iteration_circuit(N: int, truths, extra_idle: int = 0):
    """Model-B oracle (src.circuits.bitmap_oracle) followed by the diffusion, on n + K
    (+ extra_idle) qubits.  Implements -(2|s><s| - 1)(1 - 2 P_marked)."""
    from .circuits import bitmap_oracle, diffusion
    n = int(round(math.log2(N)))
    K = len(truths)
    qc = bitmap_oracle(N, truths, extra_ancillas=extra_idle)
    qc.compose(diffusion(n, idle=K + extra_idle), range(n + K + extra_idle), inplace=True)
    return qc


def controlled_iteration_structured(N: int, truths, phase_fix: bool = False):
    """Controlled Grover iteration that controls only the two reflection cores.

    Qubit 0 is the control, then the n index qubits, then the K flags.  The flag
    computation and the H/X conjugations are left uncontrolled because they cancel
    when the control is off, so this equals grover_iteration_circuit(...).control(1).
    ``phase_fix`` adds Z on the control, turning the built iterate (which equals
    -(2|s><s| - 1)(1 - 2 P_marked)) into the textbook iterate with eigenphases +-2 theta.
    """
    from qiskit import QuantumCircuit, QuantumRegister
    from .circuits import bitmap_flag_block
    n = int(round(math.log2(N)))
    K = len(truths)
    c = QuantumRegister(1, "c")
    idx = QuantumRegister(n, "i")
    fl = QuantumRegister(K, "f")
    qc = QuantumCircuit(c, idx, fl, name="c_grover_iteration")
    for j in range(K):
        bitmap_flag_block(qc, idx, fl[j], truths[j], N)
    _mark_core(qc, [c[0]], list(fl))
    for j in reversed(range(K)):
        bitmap_flag_block(qc, idx, fl[j], truths[j], N)
    qc.h(idx)
    qc.x(idx)
    _mark_core(qc, [c[0]], list(idx))
    qc.x(idx)
    qc.h(idx)
    if phase_fix:
        qc.z(c[0])
    return qc


def ylc_oracle_circuit(N: int, truths, beta: float):
    """S_t(beta) = 1 - (1 - e^{i beta}) |T><T| in model B: flags, multi-controlled phase, uncompute."""
    from qiskit import QuantumCircuit, QuantumRegister
    from .circuits import bitmap_flag_block
    n = int(round(math.log2(N)))
    K = len(truths)
    idx = QuantumRegister(n, "i")
    fl = QuantumRegister(K, "f")
    qc = QuantumCircuit(idx, fl, name="ylc_oracle")
    for j in range(K):
        bitmap_flag_block(qc, idx, fl[j], truths[j], N)
    _mcphase(qc, beta, list(fl))
    for j in reversed(range(K)):
        bitmap_flag_block(qc, idx, fl[j], truths[j], N)
    return qc


def ylc_diffusion_circuit(n: int, alpha: float, idle: int = 0):
    """S_s(alpha) = 1 - (1 - e^{-i alpha}) |s><s| = H X [phase e^{-i alpha} on |1..1>] X H."""
    from qiskit import QuantumCircuit, QuantumRegister
    idx = QuantumRegister(n, "i")
    regs = [idx]
    if idle:
        regs.append(QuantumRegister(idle, "f"))
    qc = QuantumCircuit(*regs, name="ylc_diffusion")
    qc.h(idx)
    qc.x(idx)
    _mcphase(qc, -alpha, list(idx))
    qc.x(idx)
    qc.h(idx)
    return qc


def mcphase_flags_circuit(K: int, idle: int, angle: float = 0.7):
    """Multi-controlled phase on K flags with ``idle`` spare qubits (layout of B_mark in cell_costs)."""
    from qiskit import QuantumCircuit, QuantumRegister
    f = QuantumRegister(K, "f")
    regs = [f]
    if idle:
        regs.append(QuantumRegister(idle, "a"))
    qc = QuantumCircuit(*regs)
    _mcphase(qc, angle, list(f))
    return qc


def ylc_iterate_circuit(N: int, truths, alpha: float, beta: float):
    """One generalised iterate G(alpha, beta) (up to its global sign) on n + K qubits."""
    n = int(round(math.log2(N)))
    K = len(truths)
    qc = ylc_oracle_circuit(N, truths, beta)
    qc.compose(ylc_diffusion_circuit(n, alpha, idle=K), range(n + K), inplace=True)
    return qc


def ylc_search_circuit(N: int, truths, L: int, delta: float):
    """H^n followed by the l generalised iterates G(alpha_j, beta_j) (global phases dropped)."""
    from qiskit import QuantumCircuit
    n = int(round(math.log2(N)))
    K = len(truths)
    alpha, beta = ylc_phases(L, delta)
    qc = QuantumCircuit(n + K)
    qc.h(range(n))
    for a, b in zip(alpha, beta):
        qc.compose(ylc_iterate_circuit(N, truths, float(a), float(b)), range(n + K), inplace=True)
    return qc


def counting_circuit(N: int, truths, t: int):
    """Quantum counting: t counting qubits (qubit j controls G^(2^j)), inverse QFT.
    Layout: counting qubits 0..t-1, index n, flags K.  For checks on small cells only."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import QFTGate
    n = int(round(math.log2(N)))
    K = len(truths)
    cg = controlled_iteration_structured(N, truths, phase_fix=True)
    qc = QuantumCircuit(t + n + K)
    qc.h(range(t + n))
    for j in range(t):
        qubits = [j] + list(range(t, t + n + K))
        for _ in range(2 ** j):
            qc.compose(cg, qubits, inplace=True)
    qc.append(QFTGate(t).inverse(), list(range(t)))
    return qc


def iqft_circuit(t: int):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import QFTGate
    qc = QuantumCircuit(t)
    qc.append(QFTGate(t).inverse(), list(range(t)))
    return qc


def weighted(c: dict) -> float:
    return float(c["oneq"] + ALPHA * c["cx"])
