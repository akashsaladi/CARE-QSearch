from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
# First-submission (legacy) benchmark outputs are kept apart from the v3 outputs.
OUTPUT_LEGACY = ROOT / "output_legacy"
# Compiled per-cell resource table (model A and model B) written by analysis/cell_costs.py.
CELL_COSTS_CSV = ROOT / "analysis" / "results" / "cell_costs.csv"
PROFILES = ("v3", "legacy")
DATASETS = {
    "cleveland": ROOT / "heart+disease" / "processed.cleveland.data",
    "statlog": ROOT / "statlog+heart" / "heart.dat",
}

FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

LABELS = {"cleveland": "num", "statlog": "target"}
SEEDS_FULL = [11, 22, 33, 44, 55]
SEEDS_SMOKE = [11, 22]
N_FULL = [8, 16, 32, 64, 128, 256]
N_SMOKE = [8, 16]
SHOTS_FULL = [128, 256, 512, 1024, 2048, 4096]
# Smoke runs use the 1024-shot setting that the tables and figures summarise.
SHOTS_SMOKE = [1024]
NOISE_LEVELS_FULL = {
    "clean": {"two_qubit_depolarizing": 0.0, "readout": 0.0},
    "low": {"two_qubit_depolarizing": 0.001, "readout": 0.01},
    "medium": {"two_qubit_depolarizing": 0.005, "readout": 0.03},
    "high": {"two_qubit_depolarizing": 0.02, "readout": 0.05},
}
NOISE_LEVELS_SMOKE = {"clean": NOISE_LEVELS_FULL["clean"], "medium": NOISE_LEVELS_FULL["medium"]}
MISSINGNESS_FULL = [0.0, 0.05, 0.10, 0.20, 0.30]
MISSINGNESS_SMOKE = [0.0, 0.10]

# v3 profile. Global depolarising noise per Grover iteration:
#   lambda = (1 - p2)^CX_it * (1 - p1)^oneq_it, p1 = p2 / 10, readout error per index qubit.
NOISE_LEVELS_V3 = {
    "clean": {"two_qubit_depolarizing": 0.0, "one_qubit_depolarizing": 0.0, "readout": 0.0},
    "low": {"two_qubit_depolarizing": 1e-5, "one_qubit_depolarizing": 1e-6, "readout": 0.005},
    "medium": {"two_qubit_depolarizing": 1e-4, "one_qubit_depolarizing": 1e-5, "readout": 0.01},
    "high": {"two_qubit_depolarizing": 1e-3, "one_qubit_depolarizing": 1e-4, "readout": 0.02},
}
NOISE_LEVELS_V3_SMOKE = {"clean": NOISE_LEVELS_V3["clean"], "medium": NOISE_LEVELS_V3["medium"]}
# Verified search measures the index register once per circuit execution and checks the
# record classically, so every v3 quantum row describes single-shot executions.
SHOTS_V3 = [1]
# Weight of a CX gate relative to a one-qubit gate in the weighted cost C = n1q + alpha * CX.
ALPHA_V3 = 10.0
# Label of the single missing-data policy used when no value is missing.
NO_MISSING_POLICY = "none"


@dataclass(frozen=True)
class ExperimentConfig:
    mode: str
    alpha_2q: float = 10.0
    lambda_fn: float = 5.0
    lambda_fp: float = 1.0
    epsilon: float = 1e-9
    max_queries_per_dataset_full: int = 8
    max_queries_per_dataset_smoke: int = 6
    random_order_repeats: int = 3
    # "legacy" keeps the first-submission behaviour for every existing importer;
    # run_all.py selects the profile explicitly (default v3).
    profile: str = "legacy"

    @property
    def seeds(self) -> list[int]:
        return SEEDS_SMOKE if self.mode == "smoke" else SEEDS_FULL

    @property
    def ns(self) -> list[int]:
        return N_SMOKE if self.mode == "smoke" else N_FULL

    @property
    def shots(self) -> list[int]:
        if self.profile == "v3":
            return SHOTS_V3
        return SHOTS_SMOKE if self.mode == "smoke" else SHOTS_FULL

    @property
    def noise_levels(self) -> dict[str, dict[str, float]]:
        if self.profile == "v3":
            return NOISE_LEVELS_V3_SMOKE if self.mode == "smoke" else NOISE_LEVELS_V3
        return NOISE_LEVELS_SMOKE if self.mode == "smoke" else NOISE_LEVELS_FULL

    @property
    def missingness_levels(self) -> list[float]:
        return MISSINGNESS_SMOKE if self.mode == "smoke" else MISSINGNESS_FULL

    @property
    def max_queries_per_dataset(self) -> int:
        return self.max_queries_per_dataset_smoke if self.mode == "smoke" else self.max_queries_per_dataset_full

    def to_dict(self) -> dict:
        data = asdict(self)
        data["seeds"] = self.seeds
        data["N"] = self.ns
        data["shots"] = self.shots
        data["noise_levels"] = self.noise_levels
        data["missingness_levels"] = self.missingness_levels
        if self.profile == "v3":
            data["alpha_v3"] = ALPHA_V3
            data["full_mode_controlled_design"] = (
                "v3 one-factor design: noise runs use no missing data across all noise levels; missing-data runs use the "
                "clean setting across missingness levels and both missing-data policies (one policy, 'none', when nothing is "
                "missing). Classical baselines run once per missingness level. Success probabilities are exact single-shot "
                "probabilities of measuring a true match, so no shot sweep is needed."
            )
        else:
            data["full_mode_controlled_design"] = (
                "Full mode avoids an excessive Cartesian product: finite-shot runs use clean/no-missingness across all shots; "
                "noise runs use no-missingness at 1024 shots across noise levels; missing-data runs use clean noise at 1024 shots across missingness levels."
                " It uses all configured N values and full seeds with a controlled generated-query panel."
            )
        return data


OUTPUT_DIRS = [
    "configs",
    "data_summary",
    "queries",
    "raw_results",
    "aggregated_results",
    "statistical_tests",
    "tables/excel",
    "figures/png",
    "circuits",
    "logs",
    "predictions",
    "reproducibility",
    "manuscript_summary",
    "qiskit_validation",
]
