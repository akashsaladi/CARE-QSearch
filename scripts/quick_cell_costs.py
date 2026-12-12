#!/usr/bin/env python3
"""Recompile the small benchmark cells and compare them with analysis/results/cell_costs.csv.

analysis/cell_costs.py compiles all 480 cells (up to N = 256), which takes a long time. This check
compiles only the small cells with the same function (cell_row) and the same transpiler settings,
writes them to <out-dir>/cell_costs_check.csv and compares every column with the committed table.

    python scripts/quick_cell_costs.py                  # N in {8, 16}: 160 cells
    python scripts/quick_cell_costs.py --quick          # N = 8: 80 cells
    python scripts/quick_cell_costs.py --out-dir DIR --reference path/to/cell_costs.csv

Exit code 0 when every recompiled cell matches the reference (or no reference exists),
1 when any value differs.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

KEYS = ["dataset", "query_id", "seed", "N"]


def _cell_row():
    spec = importlib.util.spec_from_file_location("cell_costs", ROOT / "analysis" / "cell_costs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.cell_row


def _work(cell: dict) -> dict:
    return _cell_row()(cell)


def compare(new: pd.DataFrame, ref: pd.DataFrame) -> tuple[int, list[str]]:
    """Return (cells compared, list of differences)."""
    cols = [c for c in new.columns if c in ref.columns]
    merged = new[cols].merge(ref[cols], on=KEYS, how="left", suffixes=("", "_ref"), indicator=True)
    diffs: list[str] = []
    missing = merged[merged["_merge"] != "both"]
    for _, r in missing.iterrows():
        diffs.append(f"{r.dataset} {r.query_id} seed={r.seed} N={r.N}: not in reference")
    both = merged[merged["_merge"] == "both"]
    for c in cols:
        if c in KEYS:
            continue
        a, b = both[c], both[f"{c}_ref"]
        if pd.api.types.is_float_dtype(a) or pd.api.types.is_float_dtype(b):
            same = [(math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-12)) for x, y in zip(a, b)]
        else:
            same = [str(x) == str(y) for x, y in zip(a, b)]
        for ok, (_, r) in zip(same, both.iterrows()):
            if not ok:
                diffs.append(f"{r.dataset} {r.query_id} seed={r.seed} N={r.N} {c}: {r[c]} vs {r[c + '_ref']}")
    return len(both), diffs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="N = 8 only")
    ap.add_argument("--out-dir", default=str(ROOT / "analysis" / "results"))
    ap.add_argument("--reference", default=str(ROOT / "analysis" / "results" / "cell_costs.csv"))
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)

    from src.cells import iter_cells

    n_values = {8} if args.quick else {8, 16}
    cells = [c for c in iter_cells() if c["N"] in n_values]
    t0 = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(_work, cells, chunksize=4))
    else:
        cell_row = _cell_row()
        rows = [cell_row(c) for c in cells]
    new = pd.DataFrame(rows).sort_values(KEYS).reset_index(drop=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    new.to_csv(out / "cell_costs_check.csv", index=False)
    print(f"compiled {len(new)} cells (N in {sorted(n_values)}) in {time.time() - t0:.0f}s -> {out / 'cell_costs_check.csv'}")

    ref_path = Path(args.reference)
    if not ref_path.exists():
        print(f"no reference table at {ref_path}; nothing to compare")
        return 0
    # Round-trip through CSV so both sides have the same types.
    new = pd.read_csv(out / "cell_costs_check.csv")
    ref = pd.read_csv(ref_path)
    n_cmp, diffs = compare(new, ref)
    (out / "cell_costs_check_diffs.txt").write_text("\n".join(diffs) + ("\n" if diffs else ""), encoding="utf-8")
    if diffs:
        print(f"{len(diffs)} differences in {n_cmp} cells compared with {ref_path}; first ones:")
        for d in diffs[:10]:
            print("  " + d)
        return 1
    print(f"all {n_cmp} cells identical to {ref_path} ({len(new.columns)} columns each)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
