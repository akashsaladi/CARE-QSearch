from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_tables(raw: pd.DataFrame, agg: pd.DataFrame, queries: pd.DataFrame, dataset_summary: pd.DataFrame, out: Path) -> None:
    excel_dir = out / "tables" / "excel"
    excel_dir.mkdir(parents=True, exist_ok=True)
    for old in excel_dir.glob("*.xlsx"):
        old.unlink()
    main_methods = ["standard_grover", "CARE-QSearch-adaptive", "CARE-Fuse", "CARE-Fuse-95"]
    ablation_methods = [
        "standard_grover",
        "CARE-QSearch-oracle-M",
        "random_order_grover",
        "rarity_only_grover",
        "gate_cost_only_grover",
        "CARE-QSearch-adaptive",
        "CARE-Fuse",
        "CARE-Fuse-95",
    ]
    clean_main = raw[
        raw["method"].isin(main_methods)
        & (raw["noise_level"] == "clean")
        & (raw["missingness"] == 0)
        & (raw["shots"] == 1024)
    ]
    main_summary = clean_main.groupby(["dataset", "method"], as_index=False).agg(
        runs=("success_probability", "size"),
        success_probability_mean=("success_probability", "mean"),
        success_probability_median=("success_probability", "median"),
        recall_mean=("recall", "mean"),
        F1_mean=("F1", "mean"),
        oracle_calls_median=("oracle_calls", "median"),
        oracle_depth_mean=("oracle_depth", "mean"),
        CX_count_mean=("CX_count", "mean"),
        RAQC_median=("RAQC", "median"),
        total_resource_cost_mean=("total_resource_cost", "mean"),
        resource_utility_mean=("resource_utility", "mean"),
    )
    tradeoff_summary = raw[raw["method"].isin(main_methods)].groupby("method", as_index=False).agg(
        success_probability_mean=("success_probability", "mean"),
        success_probability_median=("success_probability", "median"),
        RAQC_mean=("RAQC", "mean"),
        RAQC_median=("RAQC", "median"),
        total_resource_cost_mean=("total_resource_cost", "mean"),
        total_resource_cost_median=("total_resource_cost", "median"),
        resource_utility_mean=("resource_utility", "mean"),
        oracle_depth_mean=("oracle_depth", "mean"),
        CX_count_mean=("CX_count", "mean"),
    )

    tables = {
        "table1_dataset_characteristics": dataset_summary,
        "table2_query_definitions": queries[[c for c in ["query_id", "dataset", "K", "conditions", "M", "target_prevalence", "joint_selectivity", "SCR_scores", "CARE_Fuse_order"] if c in queries.columns]],
        "table3_main_clean_performance": main_summary,
        "table4_resource_success_tradeoff": tradeoff_summary,
        "table5_scaling_results": agg.groupby(["N", "method"], as_index=False).mean(numeric_only=True),
        "table6_query_complexity": agg.groupby(["K", "method"], as_index=False).mean(numeric_only=True),
        "table7_predicate_ordering_ablation": agg[agg["method"].isin(ablation_methods)],
        "table8_noise_robustness": raw.groupby(["noise_level", "method"], as_index=False).mean(numeric_only=True),
        "table9_missing_data_robustness": raw.groupby(["missingness", "missing_policy", "method"], as_index=False).mean(numeric_only=True),
        "table10_full_ablation": agg[agg["method"].isin(ablation_methods)],
        "table11_cross_dataset_summary": agg.groupby(["dataset", "method"], as_index=False).mean(numeric_only=True),
    }
    workbook_path = excel_dir / "all_tables.xlsx"
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        for name, df in tables.items():
            df = df.copy()
            sheet_name = name.replace("table", "t", 1)[:31]
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    for name, df in tables.items():
        df = df.copy()
        df.to_excel(excel_dir / f"{name}.xlsx", index=False)


# ---------------------------------------------------------------------------
# v3 profile tables (built from the v3_numbers dictionary of statistics.build_v3_numbers)
# ---------------------------------------------------------------------------

def _stat(entry: dict | None, key: str):
    if not entry:
        return float("nan")
    v = entry.get(key)
    return float("nan") if v is None else v


def _ci(entry: dict | None, key: str, i: int):
    if not entry or not entry.get(key):
        return float("nan")
    v = entry[key][i]
    return float("nan") if v is None else v


def _method_table(scope: dict) -> pd.DataFrame:
    rows = []
    for method, s in scope.items():
        succ, ecs, cost = s.get("success_probability"), s.get("ECS"), s.get("total_resource_cost")
        rows.append({
            "method": method,
            "info_regime": s.get("info_regime", ""),
            "rows": s.get("rows"),
            "success_mean": _stat(succ, "mean"),
            "success_sd": _stat(succ, "sd"),
            "success_ci_low": _ci(succ, "mean_ci95", 0),
            "success_ci_high": _ci(succ, "mean_ci95", 1),
            "oracle_cx_mean": _stat(s.get("oracle_cx"), "mean"),
            "oracle_cx_sd": _stat(s.get("oracle_cx"), "sd"),
            "oracle_depth_mean": _stat(s.get("oracle_depth"), "mean"),
            "oracle_depth_sd": _stat(s.get("oracle_depth"), "sd"),
            "iterations_mean": _stat(s.get("grover_iterations"), "mean"),
            "total_cost_mean": _stat(cost, "mean"),
            "total_cost_sd": _stat(cost, "sd"),
            "total_cx_mean": _stat(s.get("total_cx"), "mean"),
            "ECS_mean": _stat(ecs, "mean"),
            "ECS_sd": _stat(ecs, "sd"),
            "ECS_median": _stat(ecs, "median"),
            "ECS_median_ci_low": _ci(ecs, "median_ci95", 0),
            "ECS_median_ci_high": _ci(ecs, "median_ci95", 1),
            "ECS_nonfinite_rows": (ecs or {}).get("n_nonfinite", 0),
        })
    return pd.DataFrame(rows)


def _write(df: pd.DataFrame, out: Path, name: str) -> None:
    csv_dir = out / "tables" / "csv_v3"
    md_dir = out / "tables" / "markdown_v3"
    csv_dir.mkdir(parents=True, exist_ok=True)
    md_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_dir / f"{name}.csv", index=False)
    try:
        text = df.to_markdown(index=False, floatfmt=".4g")
    except ImportError:  # tabulate missing
        text = df.to_string(index=False)
    (md_dir / f"{name}.md").write_text(text + "\n", encoding="utf-8")


def write_tables_v3(numbers: dict, dataset_summary: pd.DataFrame, queries: pd.DataFrame, out: Path) -> None:
    out = Path(out)
    _write(dataset_summary, out, "table_v3_datasets")
    _write(queries, out, "table_v3_queries")
    _write(_method_table(numbers["clean"]), out, "table_v3_clean_by_method")
    _write(_method_table(numbers["all_conditions"]), out, "table_v3_all_conditions_by_method")
    frames = []
    for level, scope in numbers.get("by_noise_level", {}).items():
        t = _method_table(scope)
        t.insert(0, "noise_level", level)
        frames.append(t)
    if frames:
        _write(pd.concat(frames, ignore_index=True), out, "table_v3_by_noise_level")
    frames = []
    for key, scope in numbers.get("by_missingness", {}).items():
        miss, pol = key.split("|", 1)
        t = _method_table(scope)
        t.insert(0, "missing_policy", pol)
        t.insert(0, "missingness", float(miss))
        frames.append(t)
    if frames:
        _write(pd.concat(frames, ignore_index=True), out, "table_v3_by_missingness")
    rows = []
    for key in [k for k in numbers if k.startswith("paired_vs_")]:
        for scope in ["clean", "all_conditions"]:
            for method, res in numbers[key].get(scope, {}).items():
                for metric, e in res.items():
                    if not isinstance(e, dict):
                        continue
                    rows.append({
                        "baseline": key[len("paired_vs_"):], "scope": scope, "method": method, "metric": metric,
                        "n_pairs": res.get("n_pairs"), "n_finite_pairs": e.get("n_finite_pairs"),
                        "mean_difference": e.get("mean_difference"),
                        "mean_difference_ci_low": (e.get("mean_difference_ci95") or [None, None])[0],
                        "mean_difference_ci_high": (e.get("mean_difference_ci95") or [None, None])[1],
                        "median_difference": e.get("median_difference"), "median_ratio": e.get("median_ratio"),
                        "share_lower": e.get("share_lower"), "share_equal": e.get("share_equal"),
                        "share_higher": e.get("share_higher"),
                    })
    _write(pd.DataFrame(rows), out, "table_v3_paired_differences")
    _write(pd.DataFrame(numbers["row_counts"]["by_method_and_condition"]), out, "table_v3_row_counts")
    order = numbers.get("ordering_ablation_check", {})
    if order:
        _write(pd.DataFrame([{"method": k, **v} for k, v in order.items()]), out, "table_v3_ordering_ablation")
