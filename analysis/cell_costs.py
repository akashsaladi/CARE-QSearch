#!/usr/bin/env python3
"""Compiled resource table for every benchmark cell (shared by the analysis scripts).

For each of the 480 cells (dataset, query, seed, N) this compiles, with Qiskit
(basis {cx, rz, sx, x}, optimisation level 2, seed 11, no coupling map):

  model B (compiled bitmap, data loading included)
    B_oracle_*      single-stage phase oracle, predicates in written order
    B_diff_*        diffusion on the n index qubits (K idle flag qubits available)
    B_zref_*        reflection about |0..0> on n qubits (K idle flags)
    B_mark_*        multi-controlled Z on the K flags (n idle qubits)
    B_flag_*        per-predicate flag block (compute half only), '|'-joined, written order
    B_phase_*       per-predicate direct phase oracle (no flag), '|'-joined, written order
    B_markedset_*   phase oracle written from the marked set (presupposes the answer)
  model A (attribute access, data loading excluded)
    A_oracle_*      comparators (compute + uncompute) + flag marking, compositional
    A_cmp_*         per-predicate comparator block, '|'-joined, written order

'*' is cx, depth and oneq.  Also stored: n, M, M_full, N_full, true counts t_j and
prevalences s_j = t_j / N on the subset, the independence estimate N * prod s_j,
and the predicate labels.

Usage (repository root):  python analysis/cell_costs.py [--workers 4]
Writes analysis/results/cell_costs.csv
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

RESULTS = ROOT / "analysis" / "results"


def _join(vals) -> str:
    return "|".join(str(int(v)) for v in vals)


def cell_row(cell: dict) -> dict:
    from src import circuits as C
    from src.query_generator import evaluate_condition

    sub, conds, N = cell["sub"], cell["conditions"], cell["N"]
    n = int(round(math.log2(N)))
    K = len(conds)
    truths = [set(map(int, sub.index[evaluate_condition(sub, c).to_numpy(dtype=bool)])) for c in conds]
    t = [len(x) for x in truths]
    s = [x / N for x in t]
    row = {k: cell[k] for k in ("dataset", "query_id", "K", "seed", "N", "M", "M_full", "N_full")}
    row["n"] = n
    row["labels"] = " | ".join(c.label() for c in conds)
    row["true_counts"] = _join(t)
    row["prevalences"] = "|".join(f"{v:.6f}" for v in s)
    row["M_independence"] = N * math.prod(s)
    row["marked"] = _join(sorted(cell["marked"]))

    def put(prefix: str, c: dict) -> None:
        row[f"{prefix}_cx"] = c["cx"]
        row[f"{prefix}_depth"] = c["depth"]
        row[f"{prefix}_oneq"] = c["oneq"]

    put("B_oracle", C.count_ops(C.bitmap_oracle(N, truths)))
    put("B_diff", C.diffusion_counts(n, idle=K))
    put("B_zref", C.zero_reflection_counts(n, idle=K))
    put("B_mark", C.mark_flags_counts(K, idle=n))
    put("B_markedset", C.count_ops(C.marked_set_oracle(N, cell["marked"], K=K)))
    flags = [C.count_ops(C.bitmap_block_circuit(N, tr, K)) for tr in truths]
    phases = []
    for tr in truths:
        from qiskit import QuantumCircuit, QuantumRegister

        idx = QuantumRegister(n, "i")
        fl = QuantumRegister(K, "f")
        qc = QuantumCircuit(idx, fl)
        C.bitmap_phase_block(qc, idx, tr, N)
        phases.append(C.count_ops(qc))
    for key in ("cx", "depth", "oneq"):
        row[f"B_flag_{key}"] = _join(f[key] for f in flags)
        row[f"B_phase_{key}"] = _join(p[key] for p in phases)
    put("A_oracle", C.attribute_oracle_counts(conds))
    cmps = [C.comparator_block_counts(c.feature, c.op, float(c.value)) for c in conds]
    for key in ("cx", "depth", "oneq"):
        row[f"A_cmp_{key}"] = _join(c[key] for c in cmps)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    from src.cells import iter_cells

    cells = list(iter_cells())
    cells.sort(key=lambda c: c["N"], reverse=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(cell_row, c) for c in cells]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 40 == 0:
                print(f"{i}/{len(cells)} cells, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values(["dataset", "query_id", "seed", "N"]).reset_index(drop=True)
    df.to_csv(RESULTS / "cell_costs.csv", index=False)
    print(f"wrote {len(df)} rows to {RESULTS / 'cell_costs.csv'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
