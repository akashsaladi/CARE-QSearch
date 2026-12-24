# CARE-QSearch Run Commands

## Reproducing the benchmark

`run_all.py` has two profiles. They are different benchmarks:

| | Rows | Results |
|---|---:|---|
| Legacy, stored run | 119,040 | `output_legacy/reference/first_submission_output/` |
| Legacy, current code (`--profile legacy`) | 131,520 | written to `output_legacy/` |
| v3 (`--profile v3`, the default) | 96,000 | written to `output/` |

The current legacy code adds 12,480 first-peak (exact-k) rows to the original design. The IEEE
Access manuscript reports the legacy numbers. The v3 benchmark and the separate studies in
`analysis/` are exploratory and are not reported in it.

Install the pinned requirements (Python 3.11; see the README for a virtual environment):

```bash
python3 -m pip install -r requirements.txt
```

Check the data files (they are in the repository; the script downloads them from UCI only if
they are missing or altered):

```bash
python3 scripts/fetch_data.py
```

Run every step in order (data check, legacy benchmark, v3 benchmark, every analysis script,
optional paper build). This takes many hours:

```bash
python3 reproduce.py --all
```

Useful variants:

```bash
python3 reproduce.py --list                          # the steps and what they run
python3 reproduce.py --quick                         # fast subset; results in analysis/results/quick/
python3 reproduce.py --quick --steps data,cell_costs # the check that the CI workflow runs
python3 reproduce.py --all --skip legacy,paper       # everything except these steps
python3 reproduce.py --all --workers 2               # 2 worker processes; v3 benchmark in 2 shards
python3 reproduce.py --all --python /path/to/python  # run the steps with another interpreter
```

`reproduce.py` keeps going after a failed step, writes each step's console output to
`<out-dir>/reproduce_logs/<step>.log`, prints a pass/fail table with timings at the end and saves
it to `<out-dir>/reproduce_summary.json`. A script that is not in the checkout is reported as
"not available". In `--quick` mode a script without a `--quick` option is skipped, and the
`cell_costs` step recompiles the N = 8 cells with `scripts/quick_cell_costs.py` and compares
them with `analysis/results/cell_costs.csv`.

The individual commands that `reproduce.py --all` runs, from the repository root:

```bash
python3 scripts/fetch_data.py
python3 run_all.py --mode full --force --profile legacy        # writes output_legacy/
python3 run_all.py --mode full --force --profile v3            # writes output/
python3 analysis/cell_costs.py
python3 analysis/compiled_ordering_study.py
python3 analysis/compiled_policy_study.py
python3 analysis/unknown_m_study.py
python3 analysis/staged_search_study.py
python3 analysis/noisy_circuit_validation.py
python3 analysis/cluster_stats.py --raw output/raw_results/raw_results.csv
python3 analysis/dataset_overlap_check.py
python3 analysis/theory_checks.py
python3 analysis/exact_k_bootstrap.py output_legacy/raw_results/raw_results.csv
python3 analysis/fuse95_independence_run.py . cleveland
python3 analysis/fuse95_independence_run.py . statlog
```

Sharded v3 benchmark (what `--workers 2` does):

```bash
python3 run_all.py --mode full --force --profile v3 --shard 0/2 &
python3 run_all.py --mode full --force --profile v3 --shard 1/2 &
wait
python3 run_all.py --mode full --profile v3 --merge
```

`exact_k_bootstrap.py` and `fuse95_independence_run.py` write their output next to the script;
`reproduce.py` runs a temporary copy of each inside the results folder so that their output
lands there instead.

## Benchmark modes

If Qiskit/Aer segfaults on your Python build, run without Qiskit metrics in the benchmark.
This is the default of the legacy profile, where Qiskit metrics are opt-in with
`CARE_USE_QISKIT=1`. The v3 profile always uses Qiskit to compile its costs.

Run a quick validation of the legacy profile (leave out `--profile legacy` to check v3):

```bash
MPLCONFIGDIR=/tmp/mplconfig python3 run_all.py --mode smoke --force --profile legacy
```

Run the full legacy benchmark (131,520 rows) and replace old outputs in `output_legacy/`.
The stored run in `output_legacy/reference/` is not touched.
This includes `CARE-Fuse`, the cost/selectivity-aware fixed-budget method, and
`CARE-Fuse-95`, the success-constrained variant:

```bash
MPLCONFIGDIR=/tmp/mplconfig python3 run_all.py --mode full --force --profile legacy
```

Opt-in Qiskit small-N circuit metrics in the legacy benchmark only if your Qiskit installation is stable:

```bash
CARE_USE_QISKIT=1 MPLCONFIGDIR=/tmp/mplconfig python3 run_all.py --mode full --force --profile legacy
```

Recommended instead of mixing Qiskit into the full run: a separate small-N Qiskit check,
which writes to `output_legacy/qiskit_validation/`:

```bash
MPLCONFIGDIR=/tmp/mplconfig python3 run_all.py --mode qiskit-validation
```

Regenerate legacy tables and summaries from existing raw results (use `--profile v3` for v3):

```bash
MPLCONFIGDIR=/tmp/mplconfig python3 run_all.py --mode analysis-only --force --profile legacy
```

Regenerate legacy figures, tables and summaries from existing raw results:

```bash
MPLCONFIGDIR=/tmp/mplconfig python3 run_all.py --mode plots-only --force --profile legacy
```

`--profile v3` (the default) writes to `output/` and `--profile legacy` to `output_legacy/`;
smoke runs use a `smoke` sub-folder of either. `--output-dir DIR` chooses another folder.
`--force` removes the regenerated sub-folders of the output folder before a smoke or full run,
so manual reruns replace previous results. For analysis-only and plots-only, `--force`
refreshes derived outputs from the existing raw results.

On Windows PowerShell, set the Matplotlib folder with `$env:MPLCONFIGDIR="$env:TEMP\mplconfig"`
and use `python` instead of `python3`.

Primary outputs after a legacy run:

- PNG figures: `output_legacy/figures/png/`
- Excel workbook: `output_legacy/tables/excel/all_tables.xlsx`
- Individual Excel tables: `output_legacy/tables/excel/table*.xlsx`
- Small-N Qiskit validation workbook: `output_legacy/qiskit_validation/qiskit_smallN_validation.xlsx`

Primary outputs after a v3 run:

- Key numbers: `output/manuscript_summary/key_numbers.txt`
- Tables: `output/tables/csv_v3/` and `output/tables/markdown_v3/`
- Figures: `output/figures/png/v3_*.png`

The analysis scripts write to `analysis/results/`, except the two noted above.
