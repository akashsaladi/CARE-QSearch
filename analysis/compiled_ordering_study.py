#!/usr/bin/env python3
"""Does predicate order change the cost of a compiled Grover oracle?

For every benchmark cell (2 datasets x 8 queries x 5 seeds x 6 sizes) the
single-stage oracle is built as an explicit Qiskit circuit for many predicate
orders and transpiled; CX count, depth and one-qubit count are recorded.

  model B (compiled bitmap): one flag per predicate, written by a one-bit lookup
      table over the N records; data loading is inside the circuit.
  model A (attribute access): comparators on loaded attribute registers; data
      loading excluded.  Model-A cost does not depend on the subset, so it is
      computed once per query and order.

Orders: all K! permutations when K <= 3 or N <= 16, otherwise the method orders
plus random permutations (up to 10 extra).  Cells with N <= 16 are also routed on
a heavy-hex coupling map (distance 3, 19 qubits).

Usage (from the repository root):
  python analysis/compiled_ordering_study.py [--workers 6] [--max-n 256]
Writes analysis/results/compiled_ordering_cells.csv,
analysis/results/compiled_ordering_attribute.csv and compiled_ordering_summary.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = ROOT / "analysis" / "results"
METHOD_ORDERS = ["standard", "random", "rarity", "cost", "care", "care_fuse"]


def _orders_for_cell(cell: dict, alpha: float, eps: float) -> list[tuple[tuple[int, ...], str]]:
    from src.query_generator import order_conditions

    conds = cell["conditions"]
    K = len(conds)
    labels = [c.label() for c in conds]
    named: dict[tuple[int, ...], str] = {}
    for m in METHOD_ORDERS:
        ordered = order_conditions(cell["sub"], conds, m, alpha, eps, seed=cell["seed"])
        key = tuple(labels.index(c.label()) for c in ordered)
        named.setdefault(key, m)
    rev = tuple(reversed(range(K)))
    named.setdefault(rev, "reverse")
    if K <= 3 or cell["N"] <= 16:
        perms = list(itertools.permutations(range(K)))
    else:
        rng = np.random.default_rng(1000 + cell["seed"] + cell["N"])
        perms = list(named.keys())
        while len(perms) < min(math.factorial(K), len(named) + 10):
            p = tuple(int(x) for x in rng.permutation(K))
            if p not in perms:
                perms.append(p)
    out = []
    for p in perms:
        out.append((p, named.get(p, "perm")))
    for p, name in named.items():
        if p not in [q for q, _ in out]:
            out.append((p, name))
    return out


def _run_cell(cell: dict, alpha: float, eps: float) -> list[dict]:
    from qiskit.transpiler import CouplingMap

    from src import circuits as C
    from src.query_generator import evaluate_condition

    sub, conds, N = cell["sub"], cell["conditions"], cell["N"]
    truths = [set(map(int, sub.index[evaluate_condition(sub, c).to_numpy(dtype=bool)])) for c in conds]
    base = {k: cell[k] for k in ("dataset", "query_id", "K", "seed", "N", "M")}
    base["true_counts"] = "|".join(str(len(t)) for t in truths)
    rows = []
    hh = CouplingMap.from_heavy_hex(3) if N <= 16 else None
    for order, kind in _orders_for_cell(cell, alpha, eps):
        t0 = time.perf_counter()
        qc = C.bitmap_oracle(N, truths, order)
        c = C.count_ops(qc)
        row = {**base, "order": "-".join(map(str, order)), "order_kind": kind,
               "cx": c["cx"], "depth": c["depth"], "oneq": c["oneq"], "qubits": c["qubits"]}
        if hh is not None:
            ch = C.count_ops(qc, coupling_map=hh)
            row.update({"cx_heavyhex": ch["cx"], "depth_heavyhex": ch["depth"]})
        row["compile_s"] = time.perf_counter() - t0
        rows.append(row)
    # compositional estimate: each flag block compiled on its own (same width),
    # counted twice (compute and uncompute), plus the flag-marking gate
    K = len(conds)
    comp_cx = comp_depth = comp_oneq = 0
    for j in range(K):
        cb = C.count_ops(C.bitmap_block_circuit(N, truths[j], K))
        comp_cx += 2 * cb["cx"]
        comp_depth += 2 * cb["depth"]
        comp_oneq += 2 * cb["oneq"]
    mk = C.mark_flags_counts(K, idle=int(round(math.log2(N))))
    ms = C.count_ops(C.marked_set_oracle(N, cell["marked"], K=K))
    for r in rows:
        r["compositional_cx"] = comp_cx + mk["cx"]
        r["compositional_depth"] = comp_depth + mk["depth"]
        r["compositional_oneq"] = comp_oneq + mk["oneq"]
        r["marked_set_cx"] = ms["cx"]
        r["marked_set_depth"] = ms["depth"]
    return rows


def _run_attribute(query_id: str, dataset: str, conds, alpha: float, eps: float, sub) -> list[dict]:
    from src import circuits as C

    K = len(conds)
    rows = []
    perms = list(itertools.permutations(range(K)))
    for order in perms:
        for shared in (True, False):
            c = C.count_ops(C.attribute_oracle_circuit(conds, order, shared_ancillas=shared))
            rows.append({"dataset": dataset, "query_id": query_id, "K": K, "order": "-".join(map(str, order)),
                         "ancillas": "shared" if shared else "separate",
                         "cx": c["cx"], "depth": c["depth"], "oneq": c["oneq"], "qubits": c["qubits"]})
    comp = C.attribute_oracle_counts(conds)
    for r in rows:
        r["compositional_cx"] = comp["cx"]
        r["compositional_depth"] = comp["depth"]
    return rows


def summarise(cells: pd.DataFrame, attr: pd.DataFrame) -> dict:
    out: dict = {}
    multi = cells[cells.K >= 2]
    g = multi.groupby(["dataset", "query_id", "seed", "N"])
    spread = g.agg(cx_min=("cx", "min"), cx_max=("cx", "max"), cx_mean=("cx", "mean"),
                   d_min=("depth", "min"), d_max=("depth", "max"), d_mean=("depth", "mean"),
                   n_orders=("cx", "size"))
    spread["cx_rel_spread"] = (spread.cx_max - spread.cx_min) / spread.cx_mean
    spread["depth_rel_spread"] = (spread.d_max - spread.d_min) / spread.d_mean
    out["model_B_cells_with_orderings"] = int(len(spread))
    out["model_B_orders_compiled"] = int(len(multi))
    for col in ("cx_rel_spread", "depth_rel_spread"):
        s = spread[col]
        out[f"model_B_{col}"] = {"median": float(s.median()), "mean": float(s.mean()), "p95": float(s.quantile(0.95)),
                                 "max": float(s.max()), "share_zero": float((s == 0).mean())}
    # CARE order versus the mean over all compiled orders of the same cell
    care = multi[multi.order_kind.isin(["care", "care_fuse"])].copy()
    care = care.merge(spread[["cx_mean", "d_mean", "cx_min", "d_min"]].reset_index(), on=["dataset", "query_id", "seed", "N"])
    for kind in ("care", "care_fuse"):
        sel = care[care.order_kind == kind]
        if len(sel):
            out[f"model_B_{kind}_cx_vs_mean"] = float((sel.cx / sel.cx_mean - 1).mean())
            out[f"model_B_{kind}_depth_vs_mean"] = float((sel.depth / sel.d_mean - 1).mean())
            out[f"model_B_{kind}_is_cx_min_share"] = float((sel.cx == sel.cx_min).mean())
    if "cx_heavyhex" in multi:
        hh = multi.dropna(subset=["cx_heavyhex"])
        gh = hh.groupby(["dataset", "query_id", "seed", "N"]).agg(mn=("cx_heavyhex", "min"), mx=("cx_heavyhex", "max"),
                                                                    me=("cx_heavyhex", "mean"),
                                                                    dmn=("depth_heavyhex", "min"), dmx=("depth_heavyhex", "max"),
                                                                    dme=("depth_heavyhex", "mean"))
        out["model_B_heavyhex_cells"] = int(len(gh))
        out["model_B_heavyhex_cx_rel_spread_median"] = float(((gh.mx - gh.mn) / gh.me).median())
        out["model_B_heavyhex_cx_rel_spread_max"] = float(((gh.mx - gh.mn) / gh.me).max())
        out["model_B_heavyhex_depth_rel_spread_median"] = float(((gh.dmx - gh.dmn) / gh.dme).median())
        out["model_B_heavyhex_depth_rel_spread_max"] = float(((gh.dmx - gh.dmn) / gh.dme).max())
        out["model_B_heavyhex_cx_overhead_mean"] = float((hh.cx_heavyhex / hh.cx).mean())
    # scaling of compiled cost with N (standard order)
    std = cells[cells.order_kind == "standard"]
    out["model_B_standard_cx_by_N"] = {int(k): float(v) for k, v in std.groupby("N").cx.mean().items()}
    out["model_B_standard_depth_by_N"] = {int(k): float(v) for k, v in std.groupby("N").depth.mean().items()}
    out["marked_set_cx_by_N"] = {int(k): float(v) for k, v in std.groupby("N").marked_set_cx.mean().items()}
    # model A
    ga = attr.groupby(["dataset", "query_id", "ancillas"]).agg(cx_min=("cx", "min"), cx_max=("cx", "max"),
                                                                d_min=("depth", "min"), d_max=("depth", "max"))
    out["model_A_cx_identical_all_orders_share"] = float((ga.cx_min == ga.cx_max).mean())
    out["model_A_depth_rel_spread_max"] = float(((ga.d_max - ga.d_min) / ga.d_min).max())
    out["model_A_depth_rel_spread_by_ancillas"] = {
        a: float(((s.d_max - s.d_min) / s.d_min).max()) for a, s in ga.groupby(level="ancillas")
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--max-n", type=int, default=256)
    args = ap.parse_args()

    from src.cells import benchmark_queries, iter_cells
    from src.config import ExperimentConfig
    from src.data_loader import load_all

    cfg = ExperimentConfig(mode="full")
    datasets = load_all()
    queries = benchmark_queries(datasets, cfg)
    cells = [c for c in iter_cells(datasets, queries, cfg) if c["N"] <= args.max_n]
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f"{len(cells)} cells, {args.workers} workers", flush=True)

    rows: list[dict] = []
    t0 = time.time()
    # big cells first so the pool stays busy
    cells.sort(key=lambda c: (c["N"] * math.factorial(min(c["K"], 4))), reverse=True)
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=6) as ex:
        futs = {ex.submit(_run_cell, c, cfg.alpha_2q, cfg.epsilon): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rows.extend(f.result())
            except Exception as exc:  # keep going; record the failure
                c = futs[f]
                print(f"  FAILED {c['dataset']} {c['query_id']} seed={c['seed']} N={c['N']}: {exc!r}", flush=True)
            if i % 20 == 0:
                print(f"  {i}/{len(cells)} cells  {time.time() - t0:.0f}s", flush=True)
    cell_df = pd.DataFrame(rows).sort_values(["dataset", "query_id", "seed", "N", "order"])
    cell_df.to_csv(RESULTS / "compiled_ordering_cells.csv", index=False)

    attr_rows: list[dict] = []
    for _, q in queries.iterrows():
        from src.query_generator import parse_conditions

        conds = parse_conditions(q["conditions_json"])
        attr_rows.extend(_run_attribute(q["query_id"], q["dataset"], conds, cfg.alpha_2q, cfg.epsilon, None))
    attr_df = pd.DataFrame(attr_rows)
    attr_df.to_csv(RESULTS / "compiled_ordering_attribute.csv", index=False)

    import qiskit

    summary = summarise(cell_df, attr_df)
    summary["settings"] = {"basis_gates": ["cx", "rz", "sx", "x"], "optimization_level": 2, "seed_transpiler": 11,
                           "coupling_map": "none (all-to-all); heavy-hex distance 3 for N<=16",
                           "qiskit": qiskit.__version__, "python": sys.version.split()[0]}
    (RESULTS / "compiled_ordering_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
