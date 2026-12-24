<div align="center">

# CARE-QSearch

**Grover search planning for clinical record retrieval, tested in simulation on two heart-disease datasets**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Qiskit](https://img.shields.io/badge/Qiskit-2.5.1-6929C4?logo=qiskit&logoColor=white)](https://www.ibm.com/quantum/qiskit)
[![Data](https://img.shields.io/badge/Data-CC%20BY%204.0-green)](data/README.md)
[![License](https://img.shields.io/badge/License-not%20chosen-lightgrey)](#license)
[![smoke](https://github.com/akashsaladi/CARE-QSearch/actions/workflows/smoke.yml/badge.svg)](https://github.com/akashsaladi/CARE-QSearch/actions/workflows/smoke.yml)

[Overview](#overview) •
[Results](#key-results) •
[How it works](#how-it-works) •
[Quick start](#quick-start) •
[Reproducing the benchmark](#reproducing-the-benchmark) •
[Project structure](#project-structure) •
[Team](#team)

<img src="output_legacy/reference/first_submission_output/figures/png/figure4_resource_tradeoff.png" width="80%" alt="Success probability against total resource cost for each search method">

</div>

---

## Table of contents

- [Overview](#overview)
- [Key results](#key-results)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Reproducing the benchmark](#reproducing-the-benchmark)
- [Usage](#usage)
- [Project structure](#project-structure)
- [Output files](#output-files)
- [Documentation](#documentation)
- [Troubleshooting](#troubleshooting)
- [Team](#team)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Overview

A clinician often wants every patient record that meets several conditions at once, for example "age over 60 and high cholesterol and angina during exercise". Grover's algorithm can in principle find such records in about √N steps instead of N. On today's small, noisy quantum machines, though, the circuit that checks the conditions (the oracle) and the number of Grover steps decide whether the search works at all. This project asks how much a planner can save by choosing the predicate order and the step count with cost in mind.

What is in this repository:

- **Query generator**: builds conjunctive queries of 1 to 5 predicates over 13 clinical variables of the Cleveland and Statlog UCI heart-disease datasets.
- **Search methods**: standard Grover, three ordering baselines (random, rarity-only, cost-only) and four CARE variants (oracle-M, adaptive, Fuse, Fuse-95).
- **First-submission (legacy) benchmark**: 119,040 simulated runs over 6 database sizes (N = 8 to 256), 5 seeds, 4 noise levels and 5 missing-data levels, with classical baselines and paired statistical tests. The current code adds a first-peak (exact-k) baseline and generates 131,520 rows.
- **v3 benchmark**: a separate 96,000-row benchmark with compiled costs and a different noise model. It is the default profile of `run_all.py`.
- **Qiskit check**: a separate small-N run that transpiles circuits and compares their depth and CX count with the heuristic estimates.
- **Separate studies**: compiled oracle circuits (Qiskit) for every benchmark cell, iteration policies planned with an estimated or unknown number of matches, noise that grows with the iteration count, staged (nested) amplitude amplification and cluster-bootstrap statistics by query ([`analysis/`](analysis)). These studies and the v3 benchmark are exploratory and are not reported in the IEEE Access manuscript. Some of their outputs are incomplete or not committed.

> **Bottom line of the legacy benchmark:** CARE-Fuse-95 keeps success within 95% of standard Grover in 98.6% of paired runs and cuts modelled mean total cost by about 12%, most of which comes from the assumed order factor. The lower oracle depth and CX count of the CARE methods come from fixed order factors in [`src/grover.py`](src/grover.py) (0.84 for CARE, 1.00 for standard Grover), so they are assumptions of the cost model, not measurements. In the serial compute-uncompute cost model, gate count does not depend on predicate order at all. Everything here is simulation, and no hardware speedup is claimed.

---

## Key results

First-submission (legacy) benchmark, 12,480 runs per method, all conditions pooled. The numbers come from the stored 119,040-row run and are not v3 results.

For all columns of Table 5, run `python "IEEE ACCESS PAPER/analysis/iteration_rules_check.py"` from the repository root. The [script](IEEE%20ACCESS%20PAPER/analysis/iteration_rules_check.py) uses only the Python standard library and writes [the per-size counts and mean shortfalls](IEEE%20ACCESS%20PAPER/analysis/iteration_rules_check.csv) for both grids.

**Files behind the IEEE Access manuscript.** The manuscript reports these legacy numbers. The original tables, paired tests, Qiskit workbook and the complete package list of the published run (`reproducibility/requirements_freeze.txt`; Python 3.14.3, Qiskit 2.5.1) are in [`output_legacy/reference/first_submission_output/`](output_legacy/reference/first_submission_output). The analysis scripts added in the revision, with their outputs, are in [`IEEE ACCESS PAPER/analysis/`](IEEE%20ACCESS%20PAPER/analysis) (`care_analysis.py`, `repo_checks.py`, `fuse95_independence_run.py`) and [`analysis/`](analysis) (`exact_k_bootstrap.py`). The stored folder does not contain the 12,480 first-peak rows; their summary is in [`analysis/exact_k_bootstrap.json`](analysis/exact_k_bootstrap.json).

| Method | Success | Oracle depth | CX count | Total cost |
|---|---:|---:|---:|---:|
| standard Grover | 0.816 | 73.8 | 53.6 | 2464 |
| random order | 0.816 | 76.5 | 55.7 | 2526 |
| rarity-only order | 0.817 | 69.8 | 50.9 | 2377 |
| cost-only order | 0.820 | 66.8 | 48.7 | 2310 |
| CARE-QSearch-oracle-M | 0.823 | 62.4 | 45.6 | 2212 |
| CARE-QSearch-adaptive | **0.855** | 62.4 | 45.6 | 9956 |
| CARE-Fuse | 0.737 | 62.4 | 45.6 | **1571** |
| **CARE-Fuse-95** | 0.822 | 62.4 | 45.6 | 2176 |

How to read it:

- Depth and CX differences between methods equal the assumed order factors; see the note above.
- CARE-QSearch-adaptive gains 0.038 in success, but at about four times the cost of standard Grover, because it runs up to eight rounds when the number of matches is unknown.
- CARE-Fuse-95 against standard Grover, paired: success retained in 98.6% of pairs, lower total cost in 95.4% of pairs, mean cost change −288.
- Qiskit check (96 small-N cases): the median relative error of the heuristic is −45% for depth and −35% for CX.

Source: [`key_numbers.txt`](output_legacy/reference/first_submission_output/manuscript_summary/key_numbers.txt) and [`paired_tests.csv`](output_legacy/reference/first_submission_output/statistical_tests/paired_tests.csv) in `output_legacy/reference/first_submission_output/`.

<p align="center">
  <img src="output_legacy/reference/first_submission_output/figures/png/figure2_main_clean_performance.png" width="85%" alt="Success, total cost, RAQC and resource utility per method under clean conditions"><br>
  <em>Main metrics per method under clean (noise-free, no missing data) conditions.</em>
</p>

---

## How it works

These steps describe the legacy benchmark. The v3 profile uses compiled costs, its own noise model and no order factors.

```mermaid
flowchart LR
    A["UCI heart-disease data"] --> B["Generate conjunctive queries"]
    B --> C["Sample N-record subsets"]
    C --> D["Order predicates<br/>(CARE score)"]
    D --> E["Estimate oracle depth / CX"]
    E --> F["Choose Grover iterations<br/>(policy)"]
    F --> G["Success probability<br/>+ noise + shots"]
    G --> H["Tables, figures,<br/>paired tests"]
```

1. **Load data**: Cleveland (303 records) and Statlog (270 records), 13 clinical variables each ([`src/data_loader.py`](src/data_loader.py)).
2. **Build queries**: 8 templates per dataset, each a conjunction of 1 to 5 predicates ([`src/query_generator.py`](src/query_generator.py)).
3. **Order predicates**: CARE ranks predicates by rarity per unit gate cost; the baselines use written, random, rarity-only or cost-only order ([`src/care_qsearch.py`](src/care_qsearch.py)).
4. **Estimate the oracle**: a heuristic depth and CX count per predicate plus the multi-controlled gate, scaled by the method's order factor ([`src/oracle.py`](src/oracle.py)).
5. **Pick the iteration count**: standard rule, adaptive multi-round schedule, cheapest k above 50% success (Fuse), or cheapest k keeping 95% of the standard success (Fuse-95) ([`src/grover.py`](src/grover.py)).
6. **Score the run**: exact Grover success probability, attenuated by an analytic noise model, then sampled with finite shots ([`src/noise.py`](src/noise.py), [`src/metrics.py`](src/metrics.py)).
7. **Analyse**: Wilcoxon paired tests with Holm correction, Excel tables and PNG figures ([`src/statistics.py`](src/statistics.py), [`src/tables.py`](src/tables.py), [`src/plotting.py`](src/plotting.py)).

---

## Quick start

### Prerequisites

- Python 3.11 or later (the stored legacy run used Python 3.14.3, the v3 run Python 3.11.8; the versions in `requirements.txt` are exact)
- About 2 GB of free memory; the circuit compilations and noisy simulations need Qiskit and Qiskit Aer

### 1. Clone the repository

```bash
git clone https://github.com/akashsaladi/CARE-QSearch.git
cd CARE-QSearch
```

### 2. Install dependencies

Windows (PowerShell):

```powershell
python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m pip install -r requirements.txt
```

`requirements.txt` pins every third-party package the code imports, at the versions used for the stored legacy run. A fresh virtual environment avoids clashes with other projects (create one with `python -m venv .venv`).

### 3. Check the datasets

The two UCI files the code reads are included (`heart+disease/processed.cleveland.data` and `statlog+heart/heart.dat`, CC BY 4.0; see [`data/README.md`](data/README.md) for source, attribution and checksums). Check them, or download them again if they are missing:

```bash
python scripts/fetch_data.py
```

### 4. Run

Start with the smoke test, a reduced grid (2 seeds, N = 8 and 16, two noise levels):

```bash
python run_all.py --mode smoke --force --profile legacy
```

It writes to `output_legacy/smoke/`. Without `--profile legacy`, the smoke test runs v3 and writes to `output/smoke/`.

---

## Reproducing the benchmark

`run_all.py` has two profiles. They are different benchmarks, so do not compare their numbers directly.

| | Rows | Command | Where the results are |
|---|---:|---|---|
| Legacy, stored run | 119,040 | none; these are the committed results | `output_legacy/reference/first_submission_output/` |
| Legacy, current code | 131,520 | `python run_all.py --mode full --force --profile legacy` | written to `output_legacy/` |
| v3 (default profile) | 96,000 | `python run_all.py --mode full --force --profile v3` | written to `output/` |

The 131,520 rows are the 119,040 rows of the original design plus 12,480 rows for the first-peak baseline. To summarise that baseline after a full legacy run:

```bash
python analysis/exact_k_bootstrap.py output_legacy/raw_results/raw_results.csv
```

This overwrites `analysis/exact_k_bootstrap.json`. A full run takes a long time.

**Note:** with `--force`, a `full` run first deletes the generated result folders inside its output directory. For v3 that includes committed files in `output/`. A legacy run does not touch `output_legacy/reference/`.

`python reproduce.py --all` runs both profiles and all the separate studies, and takes many hours. `python reproduce.py --list` shows the steps.

---

## Usage

All modes run through `run_all.py --mode <mode>` (use `python3` on macOS / Linux).

| Command | What it does |
|---|---|
| `python run_all.py --mode smoke --force --profile legacy` | Small legacy grid to check the setup works |
| `python run_all.py --mode full --force --profile legacy` | Full legacy benchmark, 131,520 rows, with tables and figures |
| `python run_all.py --mode full --force --profile v3` | Full v3 benchmark, 96,000 rows |
| `python run_all.py --mode analysis-only --force --profile legacy` | Rebuilds legacy tables and summaries from existing raw results |
| `python run_all.py --mode plots-only --force --profile legacy` | Rebuilds legacy figures, tables and summaries from existing raw results |
| `python run_all.py --mode qiskit-validation` | Small-N Qiskit transpilation check; writes to `output_legacy/qiskit_validation/` |

If `--profile` is left out, `run_all.py` uses v3. `analysis-only` and `plots-only` need the `raw_results/` folder of the same profile, which a `full` run produces and which is not committed.

**Changing settings:** the grid lives at the top of [`src/config.py`](src/config.py):

```python
SEEDS_FULL = [11, 22, 33, 44, 55]
N_FULL = [8, 16, 32, 64, 128, 256]
MISSINGNESS_FULL = [0.0, 0.05, 0.10, 0.20, 0.30]
```

The legacy noise levels (`NOISE_LEVELS_FULL`), the v3 noise levels (`NOISE_LEVELS_V3`) and the cost weight `alpha_2q` are in the same file. To use Qiskit resource counts inside a legacy run, set `CARE_USE_QISKIT=1` (only practical for small N).

---

## Project structure

```
CARE-QSearch/
├── README.md               ← you are here
├── RUN_COMMANDS.md         ← run commands with extra notes
├── CITATION.cff            ← how to cite this repository
├── requirements.txt        ← pinned dependencies
├── reproduce.py            ← runs both benchmark profiles and the separate studies
├── run_all.py              ← benchmark entry point
├── scripts/
│   ├── fetch_data.py       ← checks (or downloads) the two UCI files
│   └── quick_cell_costs.py ← recompiles the small cells and compares with the full table
├── data/README.md          ← data source, licence, attribution, checksums
├── heart+disease/          ← processed.cleveland.data, heart-disease.names (UCI, CC BY 4.0)
├── statlog+heart/          ← heart.dat, heart.doc (UCI, CC BY 4.0)
├── src/
│   ├── config.py           ← grid, seeds, noise levels, paths
│   ├── data_loader.py      ← loads the two UCI datasets
│   ├── query_generator.py  ← builds conjunctive queries
│   ├── cells.py            ← the 480 benchmark cells (dataset, query, seed, N)
│   ├── circuits.py         ← compiled oracle, diffusion and Grover circuits
│   ├── staged.py           ← staged (nested) amplitude amplification
│   ├── unknown_m.py        ← search when the number of matches is unknown
│   ├── care_qsearch.py     ← CARE score and predicate ordering
│   ├── oracle.py           ← marked set and oracle resource estimates
│   ├── grover.py           ← iteration policies and success probability
│   ├── noise.py            ← analytic noise model
│   ├── classical_search.py ← classical baselines
│   ├── metrics.py          ← RAQC, utility and other metrics
│   ├── statistics.py       ← paired statistics
│   ├── qiskit_validation.py← small-N transpilation check
│   ├── tables.py           ← Excel tables
│   ├── plotting.py         ← figures
│   ├── run_experiments.py  ← pipeline and command-line modes
│   ├── pandas_compat.py    ← pandas settings
│   └── utils.py            ← file and logging helpers
├── analysis/
│   ├── cell_costs.py               ← compiled gate counts for every cell
│   ├── compiled_ordering_study.py  ← does predicate order change compiled cost?
│   ├── compiled_policy_study.py    ← iteration policies on compiled costs
│   ├── unknown_m_study.py          ← unknown number of matches
│   ├── staged_search_study.py      ← staged search
│   ├── noisy_circuit_validation.py ← noisy circuit simulation
│   ├── cluster_stats.py            ← cluster-bootstrap statistics by query
│   ├── dataset_overlap_check.py    ← Cleveland / Statlog record overlap
│   ├── exact_k_bootstrap.py        ← exact-k baseline
│   ├── fuse95_independence_run.py  ← Fuse-95 planned with the independence estimate
│   └── results/                    ← committed study outputs (not complete for every script)
├── output/                 ← v3 results, plus copies of first-submission files
├── output_legacy/          ← legacy results; the stored 119,040-row run is in reference/
└── IEEE ACCESS PAPER/      ← LaTeX source of the paper (build with pdflatex access_revised.tex)
```

---

## Output files

The stored legacy run is in `output_legacy/reference/first_submission_output/`:

| File | What it contains |
|---|---|
| `manuscript_summary/key_numbers.txt` | Headline numbers from the run |
| `manuscript_summary/best_results.csv` | Best method per metric |
| `manuscript_summary/claim_support_matrix.csv` | Each claim with its supporting metric and test |
| `tables/excel/all_tables.xlsx` | All result tables in one workbook |
| `tables/excel/table*.xlsx` | Individual tables (scaling, ordering ablation, noise, missing data, …) |
| `statistical_tests/paired_tests.csv` | Paired Wilcoxon tests with Holm correction |
| `qiskit_validation/qiskit_smallN_validation.xlsx` | Heuristic vs transpiled depth and CX, 96 cases |
| `queries/generated_queries.csv` | Every query used in the benchmark |
| `reproducibility/seeds.json`, `subsets.csv` | Seeds and sampled record subsets |
| `reproducibility/requirements_freeze.txt` | Exact package versions of the published run |
| `figures/png/` | Figures 1 to 4 and 6 |
| `circuits/` | Example oracle and Grover circuits (PNG and text) |

A new legacy run writes the same layout to `output_legacy/`, plus `raw_results/`, which is not committed.

The v3 results in `output/` are:

| File | What it contains |
|---|---|
| `output/manuscript_summary/key_numbers.txt`, `v3_numbers.json` | v3 headline numbers |
| `output/tables/csv_v3/`, `output/tables/markdown_v3/` | v3 tables |
| `output/figures/png/v3_*.png` | v3 figures |
| `output/configs/config.json` | v3 settings |

The Excel tables, `paired_tests.csv`, `results_summary.md`, the Qiskit workbook and Figures 1 to 4 and 6 in `output/` are copies from the first submission, not v3 results.

---

## Documentation

| Document | Who it is for |
|---|---|
| [`RUN_COMMANDS.md`](RUN_COMMANDS.md) | Anyone rerunning the experiments |
| [`results_summary.md`](output_legacy/reference/first_submission_output/manuscript_summary/results_summary.md) | Summary of the stored legacy run |
| [`qiskit_validation_summary.md`](output_legacy/reference/first_submission_output/qiskit_validation/qiskit_validation_summary.md) | Details of the Qiskit check |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError` for `processed.cleveland.data` or `heart.dat` | Run `python scripts/fetch_data.py`; it checks the SHA-256 of both files and downloads them from UCI if they are missing. |
| `fetch_data.py` reports a checksum mismatch on Windows | Git may have changed the line endings; the script already accepts CRLF copies. Any other mismatch means the file was edited: delete it and rerun the script. |
| `ImportError: Missing optional dependency 'tabulate'` | Install the pinned requirements again; `tabulate` is needed for the Markdown summary tables. |
| Qiskit or Qiskit Aer crashes (segfault) | Leave `CARE_USE_QISKIT` unset; the legacy run does not need it. The v3 profile always uses Qiskit to compile costs. |
| Matplotlib cannot write its config or cache folder | Set `MPLCONFIGDIR` to a writable folder, e.g. `$env:MPLCONFIGDIR="$env:TEMP\mplconfig"` (PowerShell) or `export MPLCONFIGDIR=/tmp/mplconfig`. |
| `analysis-only` or `plots-only` finds no results | Run `--mode full` with the same `--profile` first; raw results are not committed. |
| Committed outputs disappeared | A `full` v3 run with `--force` clears the generated folders in `output/`. Restore them with `git checkout -- output`, which also discards the new versions of those files. |

---

## Team

| Name | Role | GitHub |
|---|---|---|
| **Diwakar Diwakar** | Co-author | [@diwakardkk](https://github.com/diwakardkk) |
| **Varsha Santosh Sambhaje** | Co-author | not listed |
| **Harsha Siva Akash Saladi** | Co-author, repository maintainer | [@akashsaladi](https://github.com/akashsaladi) |

SRM University-AP, Andhra Pradesh, India. An accompanying paper is under review.

---

## Acknowledgements

- Cleveland heart-disease data: Janosi, Steinbrunn, Pfisterer and Detrano, [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease)
- Statlog (Heart) data: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/145/statlog+heart)
- [Qiskit](https://www.ibm.com/quantum/qiskit), NumPy, pandas, SciPy, Matplotlib, scikit-learn and openpyxl
- SRM University-AP for academic and computing support

---

## License

No license chosen yet, so all rights are reserved. Contact the authors before reusing the code.
