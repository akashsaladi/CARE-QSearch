#!/usr/bin/env python3
"""Run both CARE-QSearch benchmark profiles and the separate studies with one command.

The legacy profile is the first-submission benchmark plus a first-peak (exact-k) baseline: 131,520
rows, against 119,040 in the stored run under output_legacy/reference/first_submission_output/.
The v3 profile (96,000 rows) and the separate studies are exploratory and are not reported in the
IEEE Access manuscript.

    python reproduce.py --all                      # everything, in order (many hours)
    python reproduce.py --quick                    # fast subset of every step
    python reproduce.py --steps data,cell_costs    # only these steps
    python reproduce.py --all --skip legacy,paper  # everything except these
    python reproduce.py --all --workers 2          # shard the v3 benchmark over 2 processes
    python reproduce.py --list                     # show the steps and exit

Steps run in the order below. A failing step is recorded and the run continues; a script that
does not exist yet is reported as "not available". Each step writes its console output to
<log-dir>/<step>.log, and a summary is printed at the end and saved to
<out-dir>/reproduce_summary.json. The exit code is 1 if any step failed.

Full runs write the analysis results to analysis/results/ (the default --out-dir); --quick runs
write to analysis/results/quick/ so they never overwrite full results.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
PAPER_DIR = ROOT / "IEEE ACCESS PAPER"
DEFAULT_OUT = ANALYSIS / "results"


@dataclass
class Result:
    step: str
    status: str  # ok | failed | skipped | not available
    seconds: float = 0.0
    note: str = ""
    commands: list[str] = field(default_factory=list)


class Runner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.py = args.python
        self.quick = args.quick
        self.workers = max(1, args.workers)
        default_out = DEFAULT_OUT / "quick" if self.quick else DEFAULT_OUT
        self.out = Path(args.out_dir).resolve() if args.out_dir else default_out
        self.log_dir = Path(args.log_dir).resolve() if args.log_dir else self.out / "reproduce_logs"
        self.out_is_default = self.out == DEFAULT_OUT.resolve()
        self.env = dict(os.environ)
        self.env.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "care_qsearch_mpl"))
        self.env.setdefault("PYTHONIOENCODING", "utf-8")
        self.current: Result | None = None
        self._help_cache: dict[str, str] = {}

    # -- helpers ---------------------------------------------------------------------------
    def rel(self, p: Path) -> str:
        try:
            return str(p.relative_to(ROOT))
        except ValueError:
            return str(p)

    def run(self, cmd: list[str], log_name: str, cwd: Path = ROOT, background: bool = False):
        """Run a command, append its output to the step log, return the exit code (or the Popen)."""
        shown = " ".join(f'"{c}"' if (" " in c or not c) else c for c in cmd)
        if self.current is not None:
            self.current.commands.append(shown)
        print(f"    $ {shown}", flush=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = open(self.log_dir / f"{log_name}.log", "a", encoding="utf-8")
        log.write(f"$ {shown}\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=cwd, env=self.env, stdout=log, stderr=subprocess.STDOUT)
        if background:
            return proc, log
        code = proc.wait()
        log.write(f"[exit code {code}]\n")
        log.close()
        return code

    def script_options(self, script: Path) -> set[str]:
        """Command-line options a script declares, read from its source."""
        text = script.read_text(encoding="utf-8", errors="replace")
        return set(re.findall(r"""add_argument\(\s*["'](--[a-z0-9-]+)""", text))

    def run_all_help(self) -> str:
        if "run_all" not in self._help_cache:
            res = subprocess.run([self.py, "run_all.py", "--help"], cwd=ROOT, env=self.env,
                                 capture_output=True, text=True)
            self._help_cache["run_all"] = res.stdout + res.stderr
        return self._help_cache["run_all"]

    def raw_csv(self, profile: str) -> Path:
        base = ROOT / ("output" if profile == "v3" else "output_legacy")
        if self.quick:
            base = base / "smoke"
        return base / "raw_results" / "raw_results.csv"

    # -- generic analysis step -------------------------------------------------------------
    def analysis_step(self, name: str, script_rel: str, extra: list[str] | None = None) -> Result:
        script = ROOT / script_rel
        if not script.exists():
            return Result(name, "not available", note=f"{script_rel} not yet available")
        opts = self.script_options(script)
        cmd = [self.py, script_rel] + (extra or [])
        if self.quick:
            if "--quick" not in opts:
                return Result(name, "skipped", note=f"{script_rel} has no --quick option; run without --quick")
            cmd.append("--quick")
        if "--out-dir" in opts:
            cmd += ["--out-dir", str(self.out)]
        elif not self.out_is_default:
            return Result(name, "skipped",
                          note=f"{script_rel} has no --out-dir option and always writes to analysis/results")
        if "--workers" in opts:
            cmd += ["--workers", str(self.workers)]
        code = self.run(cmd, name)
        return Result(name, "ok" if code == 0 else "failed", note="" if code == 0 else f"exit code {code}")

    # -- steps -----------------------------------------------------------------------------
    def step_data(self) -> Result:
        code = self.run([self.py, "scripts/fetch_data.py"], "data")
        return Result("data", "ok" if code == 0 else "failed",
                      note="both data files present with the published SHA-256" if code == 0 else "see log")

    def _benchmark_flags_missing(self, flags: list[str]) -> list[str]:
        help_text = self.run_all_help()
        return [f for f in flags if f not in help_text]

    def step_legacy(self) -> Result:
        missing = self._benchmark_flags_missing(["--profile"])
        if missing:
            return Result("legacy", "not available", note=f"run_all.py does not accept {', '.join(missing)} yet")
        mode = "smoke" if self.quick else "full"
        code = self.run([self.py, "run_all.py", "--mode", mode, "--force", "--profile", "legacy"], "legacy")
        return Result("legacy", "ok" if code == 0 else "failed",
                      note=f"raw results: {self.rel(self.raw_csv('legacy'))}" if code == 0 else f"exit code {code}")

    def step_v3(self) -> Result:
        mode = "smoke" if self.quick else "full"
        shards = 1 if self.quick else self.workers
        need = ["--profile"] + (["--shard", "--merge"] if shards > 1 else [])
        missing = self._benchmark_flags_missing(need)
        if missing:
            return Result("v3", "not available", note=f"run_all.py does not accept {', '.join(missing)} yet")
        base = [self.py, "run_all.py", "--mode", mode, "--profile", "v3"]
        if shards == 1:
            code = self.run(base + ["--force"], "v3")
        else:
            procs = [self.run(base + ["--force", "--shard", f"{i}/{shards}"], f"v3_shard{i}", background=True)
                     for i in range(shards)]
            codes = []
            for proc, log in procs:
                c = proc.wait()
                log.write(f"[exit code {c}]\n")
                log.close()
                codes.append(c)
            if any(codes):
                return Result("v3", "failed", note=f"shard exit codes {codes}; merge not attempted")
            code = self.run(base + ["--merge"], "v3")
        return Result("v3", "ok" if code == 0 else "failed",
                      note=f"raw results: {self.rel(self.raw_csv('v3'))}" if code == 0 else f"exit code {code}")

    def step_cell_costs(self) -> Result:
        script = ANALYSIS / "cell_costs.py"
        if not script.exists():
            return Result("cell_costs", "not available", note="analysis/cell_costs.py not yet available")
        opts = self.script_options(script)
        if (self.quick and "--quick" not in opts) or (not self.out_is_default and "--out-dir" not in opts):
            # The full table takes long; recompile the small cells and compare with the committed table.
            cmd = [self.py, "scripts/quick_cell_costs.py", "--out-dir", str(self.out), "--workers", str(self.workers)]
            if self.quick:
                cmd.append("--quick")
            code = self.run(cmd, "cell_costs")
            return Result("cell_costs", "ok" if code == 0 else "failed",
                          note=("small cells recompiled and identical to analysis/results/cell_costs.csv"
                                if code == 0 else "recompiled cells differ from analysis/results/cell_costs.csv; see log"))
        return self.analysis_step("cell_costs", "analysis/cell_costs.py")

    def step_cluster_stats(self) -> Result:
        raw = self.raw_csv("v3")
        if not raw.exists():
            if not (ANALYSIS / "cluster_stats.py").exists():
                return Result("cluster_stats", "not available", note="analysis/cluster_stats.py not yet available")
            return Result("cluster_stats", "failed", note=f"{self.rel(raw)} missing; run the v3 step first")
        return self.analysis_step("cluster_stats", "analysis/cluster_stats.py", ["--raw", self.rel(raw)])

    def _copy_and_run(self, name: str, script_rel: str, runs: list[list[str]]) -> Result:
        """For scripts that write next to themselves: run a copy placed in the output folder."""
        script = ROOT / script_rel
        if not script.exists():
            return Result(name, "not available", note=f"{script_rel} not yet available")
        self.out.mkdir(parents=True, exist_ok=True)
        copy = self.out / f"_run_{script.name}"
        shutil.copy2(script, copy)
        codes = []
        try:
            for args in runs:
                codes.append(self.run([self.py, str(copy)] + args, name))
        finally:
            copy.unlink(missing_ok=True)
        ok = not any(codes)
        return Result(name, "ok" if ok else "failed",
                      note=f"outputs in {self.rel(self.out)}" if ok else f"exit codes {codes}")

    def step_exact_k(self) -> Result:
        # The exact-k comparison uses the legacy benchmark, which contains standard_grover_exact.
        candidates = [self.raw_csv("legacy"), self.raw_csv("v3")]
        raw = next((p for p in candidates if p.exists()), None)
        if raw is None:
            if not (ANALYSIS / "exact_k_bootstrap.py").exists():
                return Result("exact_k", "not available", note="analysis/exact_k_bootstrap.py not yet available")
            return Result("exact_k", "failed", note="no raw results; run the legacy step first")
        return self._copy_and_run("exact_k", "analysis/exact_k_bootstrap.py", [[str(raw)]])

    def step_fuse95(self) -> Result:
        return self._copy_and_run("fuse95", "analysis/fuse95_independence_run.py",
                                  [[str(ROOT), "cleveland"], [str(ROOT), "statlog"]])

    def step_paper(self) -> Result:
        exe = shutil.which("pdflatex")
        if exe is None:
            return Result("paper", "skipped", note="pdflatex not found (optional step)")
        build = self.out / "paper"
        build.mkdir(parents=True, exist_ok=True)
        cmd = [exe, "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={build}", "access_revised.tex"]
        codes = [self.run(cmd, "paper", cwd=PAPER_DIR) for _ in range(2)]
        pdf = build / "access_revised.pdf"
        ok = codes[-1] == 0 and pdf.exists()
        return Result("paper", "ok" if ok else "failed",
                      note=f"built {self.rel(pdf)}" if ok else f"pdflatex exit codes {codes}")


# name -> (description, how to run it)
STEPS: list[tuple[str, str]] = [
    ("data", "check the two UCI data files (download if missing)"),
    ("legacy", "first-submission benchmark plus exact-k baseline: run_all.py --profile legacy"),
    ("v3", "separate v3 benchmark: run_all.py --profile v3 (sharded with --workers > 1)"),
    ("cell_costs", "compiled resource table: analysis/cell_costs.py"),
    ("compiled_ordering", "predicate-order study: analysis/compiled_ordering_study.py"),
    ("compiled_policy", "iteration policies on compiled costs: analysis/compiled_policy_study.py"),
    ("unknown_m", "unknown marked count: analysis/unknown_m_study.py"),
    ("staged", "staged (nested) search: analysis/staged_search_study.py"),
    ("noisysim", "noisy circuit simulation: analysis/noisy_circuit_validation.py"),
    ("cluster_stats", "cluster-bootstrap statistics: analysis/cluster_stats.py --raw <v3 raw>"),
    ("overlap", "Cleveland/Statlog overlap: analysis/dataset_overlap_check.py"),
    ("theory", "numerical checks of the propositions: analysis/theory_checks.py"),
    ("exact_k", "exact-k baseline and bootstrap: analysis/exact_k_bootstrap.py <raw>"),
    ("fuse95", "Fuse-95 with the independence estimate: analysis/fuse95_independence_run.py"),
    ("paper", "optional: pdflatex access_revised.tex twice"),
]
STEP_NAMES = [s for s, _ in STEPS]

SIMPLE_ANALYSIS = {
    "compiled_ordering": "analysis/compiled_ordering_study.py",
    "compiled_policy": "analysis/compiled_policy_study.py",
    "unknown_m": "analysis/unknown_m_study.py",
    "staged": "analysis/staged_search_study.py",
    "noisysim": "analysis/noisy_circuit_validation.py",
    "overlap": "analysis/dataset_overlap_check.py",
    "theory": "analysis/theory_checks.py",
}


def parse_list(text: str | None) -> list[str]:
    if not text:
        return []
    names = [s.strip() for s in text.split(",") if s.strip()]
    bad = [n for n in names if n not in STEP_NAMES]
    if bad:
        raise SystemExit(f"unknown step(s): {', '.join(bad)}; choose from {', '.join(STEP_NAMES)}")
    return names


def fmt_time(sec: float) -> str:
    m, s = divmod(int(round(sec)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run both CARE-QSearch benchmark profiles and the separate studies.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="steps: " + ", ".join(STEP_NAMES))
    ap.add_argument("--all", action="store_true", help="run every step (the default when --steps is not given)")
    ap.add_argument("--quick", action="store_true", help="fast subset of each step; results go to analysis/results/quick")
    ap.add_argument("--steps", help="comma-separated steps to run, in the fixed order")
    ap.add_argument("--skip", help="comma-separated steps to leave out")
    ap.add_argument("--python", default=sys.executable, help="Python interpreter for the steps (default: this one)")
    ap.add_argument("--workers", type=int, default=1, help="worker processes for steps that support them, and v3 shards")
    ap.add_argument("--out-dir", default=None, help="results folder (default analysis/results, or analysis/results/quick)")
    ap.add_argument("--log-dir", default=None, help="log folder (default <out-dir>/reproduce_logs)")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    args = ap.parse_args(argv)

    if args.list:
        for name, desc in STEPS:
            print(f"  {name:<18} {desc}")
        return 0
    chosen = parse_list(args.steps) if args.steps else list(STEP_NAMES)
    skip = set(parse_list(args.skip))
    todo = [s for s in STEP_NAMES if s in chosen and s not in skip]

    r = Runner(args)
    print(f"CARE-QSearch reproduction ({'quick' if r.quick else 'full'})")
    print(f"  python : {r.py}")
    print(f"  results: {r.out}")
    print(f"  logs   : {r.log_dir}")
    print(f"  steps  : {', '.join(todo)}")
    print(f"  workers: {r.workers}")
    results: list[Result] = []
    t_start = time.time()
    for name in todo:
        print(f"\n[{name}] {dict(STEPS)[name]}", flush=True)
        t0 = time.time()
        r.current = Result(name, "")
        try:
            if name in SIMPLE_ANALYSIS:
                res = r.analysis_step(name, SIMPLE_ANALYSIS[name])
            else:
                res = getattr(r, f"step_{name}")()
        except Exception as exc:  # keep going after unexpected errors
            res = Result(name, "failed", note=f"{exc.__class__.__name__}: {exc}")
        res.seconds = time.time() - t0
        res.commands = r.current.commands
        r.current = None
        results.append(res)
        print(f"[{name}] {res.status} in {fmt_time(res.seconds)}" + (f": {res.note}" if res.note else ""), flush=True)

    total = time.time() - t_start
    print("\nSummary")
    print(f"  {'step':<18} {'status':<14} {'time':>8}  note")
    for res in results:
        print(f"  {res.step:<18} {res.status:<14} {fmt_time(res.seconds):>8}  {res.note}")
    counts = {s: sum(x.status == s for x in results) for s in ("ok", "failed", "skipped", "not available")}
    print(f"  total {fmt_time(total)}: " + ", ".join(f"{v} {k}" for k, v in counts.items()))

    r.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": "quick" if r.quick else "full",
        "python": r.py,
        "platform": platform.platform(),
        "workers": r.workers,
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_start)),
        "total_seconds": round(total, 1),
        "steps": [res.__dict__ for res in results],
    }
    (r.out / "reproduce_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
