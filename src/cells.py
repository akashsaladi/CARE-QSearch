"""Enumerate the benchmark cells (dataset, query, seed, N) exactly as run_experiments does."""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data_loader import load_all
from .oracle import marked_indices
from .query_generator import generate_queries_for_dataset, parse_conditions
from .run_experiments import subset_df


def benchmark_queries(datasets: dict[str, pd.DataFrame] | None = None, cfg: ExperimentConfig | None = None) -> pd.DataFrame:
    cfg = cfg or ExperimentConfig(mode="full")
    datasets = datasets or load_all()
    frames = []
    for name, df in datasets.items():
        qdf, _ = generate_queries_for_dataset(name, df, cfg.max_queries_per_dataset, cfg.alpha_2q, cfg.epsilon)
        frames.append(qdf)
    return pd.concat(frames, ignore_index=True)


def iter_cells(datasets: dict[str, pd.DataFrame] | None = None, queries: pd.DataFrame | None = None,
               cfg: ExperimentConfig | None = None) -> Iterator[dict]:
    """Yield one dict per (dataset, query, seed, N) cell with its subset and marked set."""
    cfg = cfg or ExperimentConfig(mode="full")
    datasets = datasets or load_all()
    queries = queries if queries is not None else benchmark_queries(datasets, cfg)
    for _, q in queries.iterrows():
        dataset = q["dataset"]
        full_df = datasets[dataset]
        conditions = parse_conditions(q["conditions_json"])
        global_matches = marked_indices(full_df, conditions)
        for seed in cfg.seeds:
            for N in cfg.ns:
                if N > len(full_df):
                    continue
                required = set(
                    np.random.default_rng(seed + len(q["query_id"])).choice(
                        sorted(global_matches), size=min(len(global_matches), max(1, min(3, N // 8))), replace=False
                    )
                )
                sub = subset_df(full_df, N, seed + int(q["K"]) * 100, required)
                if sub is None:
                    continue
                marked = marked_indices(sub, conditions)
                if len(marked) <= 0 or len(marked) >= N:
                    continue
                yield {
                    "dataset": dataset,
                    "query_id": q["query_id"],
                    "K": int(q["K"]),
                    "seed": int(seed),
                    "N": int(N),
                    "M": len(marked),
                    "conditions": conditions,
                    "sub": sub,
                    "marked": marked,
                    "M_full": len(global_matches),
                    "N_full": len(full_df),
                }
