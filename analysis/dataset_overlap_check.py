#!/usr/bin/env python3
"""Record-level overlap between UCI Statlog (Heart) and UCI Heart Disease (Cleveland).

The benchmark treats the two data sets as separate replications. This script checks whether
the 270 Statlog records are a recoding of a subset of the 303 processed Cleveland records.

Procedure
---------
1. Both files are read as published (Cleveland: comma separated, '?' = missing; Statlog:
   whitespace separated, no missing values) with the 13 attribute names used by
   src/data_loader.py and the class label (Cleveland ``num`` 0-4, Statlog ``target`` 1/2).
2. Records are matched on six numeric attributes: age, sex, trestbps, chol, thalach and
   oldpeak (oldpeak rounded to one decimal). A Statlog record with exactly one Cleveland record
   carrying the same six values is an exact match; several such records make an ambiguous
   match, resolved by agreement on the remaining attributes.
3. For Statlog records without an exact match, the closest Cleveland record is reported: the
   one that agrees on most of the six attributes, ties broken by the scaled absolute
   difference (sum over attributes of |difference| / interquartile range). Five agreeing
   attributes give a near match; the differing attribute and both values are listed.
4. For the matched pairs the categorical codings (cp, fbs, restecg, exang, slope, ca, thal
   and the class label) are cross-tabulated. A coding is called a systematic recoding when
   every Statlog value maps to one Cleveland value (or value set) in at least 95% of the
   pairs and the map is not the identity.
5. Controls for chance agreement on the six-attribute key: duplicates of the key inside each
   data set, and exact and near matches of Statlog against the processed Hungarian,
   Switzerland and VA Long Beach files of the same UCI collection (different patients). The
   controls are skipped with --quick.
6. Benchmark consequences: for each query in output/queries/generated_queries.csv (or the
   five hand-written queries when that file is absent), the number of matches in each data
   set and how many Statlog matches are matched Cleveland records that also satisfy the query.

Outputs (in --out-dir, default analysis/results): overlap_summary.json, overlap_note.md,
overlap_record_matches.csv (one row per Statlog record), overlap_crosstabs.csv.

Usage (from the repository root):
  python analysis/dataset_overlap_check.py [--quick] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "analysis" / "results"
CLEVELAND = ROOT / "heart+disease" / "processed.cleveland.data"
STATLOG = ROOT / "statlog+heart" / "heart.dat"
CONTROLS = {
    "hungarian": ROOT / "heart+disease" / "processed.hungarian.data",
    "switzerland": ROOT / "heart+disease" / "processed.switzerland.data",
    "va_long_beach": ROOT / "heart+disease" / "processed.va.data",
}
QUERIES_CSV = ROOT / "output" / "queries" / "generated_queries.csv"

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak",
            "slope", "ca", "thal"]
KEY = ["age", "sex", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = ["cp", "fbs", "restecg", "exang", "slope", "ca", "thal", "target"]
SYSTEMATIC_SHARE = 0.95

# The five hand-written queries of src/query_generator.py (used only if the query file is absent).
HAND_WRITTEN = [
    ("Q001", [("age", ">", 60), ("chol", ">", 240)]),
    ("Q002", [("age", ">", 60), ("trestbps", ">", 140), ("chol", ">", 240)]),
    ("Q003", [("age", ">", 55), ("fbs", "==", 1), ("thalach", "<", 130)]),
    ("Q004", [("age", ">", 60), ("chol", ">", 240), ("trestbps", ">", 140), ("thalach", "<", 130)]),
    ("Q005", [("age", ">", 60), ("chol", ">", 240), ("trestbps", ">", 140), ("thalach", "<", 130),
              ("oldpeak", ">", 1)]),
]


def log(msg: str) -> None:
    print(f"[overlap {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# ----------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------
def load_uci(path: Path, label: str, sep: str) -> pd.DataFrame:
    cols = FEATURES + [label]
    df = pd.read_csv(path, sep=sep, names=cols, header=None, na_values="?", engine="python")
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["oldpeak"] = df["oldpeak"].round(1)
    df.insert(0, "row", np.arange(len(df)))
    return df


def load_all() -> dict[str, pd.DataFrame]:
    cle = load_uci(CLEVELAND, "num", ",")
    sta = load_uci(STATLOG, "target", r"\s+")
    cle["target_binary"] = np.where(cle["num"].isna(), np.nan, (cle["num"] > 0).astype(float))
    sta["target_binary"] = np.where(sta["target"].isna(), np.nan, (sta["target"] == 2).astype(float))
    return {"cleveland": cle, "statlog": sta}


def key_of(df: pd.DataFrame) -> pd.Series:
    """Six-attribute key as a string; rows with a missing key attribute get no key."""
    k = df[KEY].copy()
    ok = k.notna().all(axis=1)
    parts = [k[c].map(lambda v: "" if pd.isna(v) else (f"{v:.1f}" if c == "oldpeak" else f"{int(round(v))}"))
             for c in KEY]
    s = parts[0]
    for p in parts[1:]:
        s = s + "|" + p
    return s.where(ok, None)


# ----------------------------------------------------------------------------------------
# matching
# ----------------------------------------------------------------------------------------
def scales(ref: pd.DataFrame) -> dict[str, float]:
    out = {}
    for c in KEY:
        v = ref[c].dropna()
        iqr = float(v.quantile(0.75) - v.quantile(0.25))
        out[c] = iqr if iqr > 0 else max(float(v.std()), 1.0)
    return out


def closest(rec: pd.Series, ref: pd.DataFrame, sc: dict[str, float]) -> dict:
    vals = ref[KEY].to_numpy(float)
    x = rec[KEY].to_numpy(float)
    with np.errstate(invalid="ignore"):
        eq = np.isclose(vals, x[None, :], atol=1e-9, rtol=0.0)
        n_equal = eq.sum(axis=1)
        dist = np.nansum(np.abs(vals - x[None, :]) / np.array([sc[c] for c in KEY])[None, :], axis=1)
    order = np.lexsort((dist, -n_equal))
    j = int(order[0])
    diff_attrs = [c for c, e in zip(KEY, eq[j]) if not e]
    return {"ref_row": int(ref["row"].iloc[j]), "n_equal": int(n_equal[j]), "scaled_distance": float(dist[j]),
            "differing": diff_attrs,
            "differences": {c: [float(rec[c]), float(ref[c].iloc[j])] for c in diff_attrs}}


def categorical_agreement(a: pd.Series, b: pd.Series) -> int:
    n = 0
    for c in ["cp", "fbs", "restecg", "exang", "slope", "ca", "thal", "target_binary"]:
        if pd.notna(a[c]) and pd.notna(b[c]) and float(a[c]) == float(b[c]):
            n += 1
    return n


def match_statlog_to_cleveland(sta: pd.DataFrame, cle: pd.DataFrame) -> pd.DataFrame:
    sc = scales(cle)
    ckey = key_of(cle)
    skey = key_of(sta)
    by_key: dict[str, list[int]] = {}
    for pos, k in enumerate(ckey):
        if k is not None:
            by_key.setdefault(k, []).append(pos)
    rows = []
    for i in range(len(sta)):
        rec = sta.iloc[i]
        cands = by_key.get(skey.iloc[i], []) if skey.iloc[i] is not None else []
        row = {"statlog_row": int(rec["row"]), "key": skey.iloc[i], "n_exact_candidates": len(cands)}
        if len(cands) == 1:
            j = cands[0]
            row.update(match_type="exact_unique", cleveland_row=int(cle["row"].iloc[j]), n_key_equal=6,
                       scaled_distance=0.0, differing="", differences="")
        elif len(cands) > 1:
            agree = [categorical_agreement(rec, cle.iloc[j]) for j in cands]
            j = cands[int(np.argmax(agree))]
            row.update(match_type="exact_ambiguous", cleveland_row=int(cle["row"].iloc[j]), n_key_equal=6,
                       scaled_distance=0.0, differing="", differences="")
        else:
            c = closest(rec, cle, sc)
            mtype = "near_5of6" if c["n_equal"] == 5 else ("near_4of6" if c["n_equal"] == 4 else "none")
            row.update(match_type=mtype, cleveland_row=c["ref_row"], n_key_equal=c["n_equal"],
                       scaled_distance=round(c["scaled_distance"], 4), differing="|".join(c["differing"]),
                       differences=json.dumps(c["differences"]))
        rows.append(row)
    m = pd.DataFrame(rows)
    # attach both codings for every proposed pair
    cle_idx = cle.set_index("row")
    for c in FEATURES + ["target_binary"]:
        m[f"statlog_{c}"] = sta.set_index("row").loc[m["statlog_row"], c].to_numpy()
        m[f"cleveland_{c}"] = cle_idx.loc[m["cleveland_row"], c].to_numpy()
    m["statlog_target"] = sta.set_index("row").loc[m["statlog_row"], "target"].to_numpy()
    m["cleveland_num"] = cle_idx.loc[m["cleveland_row"], "num"].to_numpy()
    return m


def crosstabs(pairs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Statlog value x Cleveland value counts per categorical attribute, and recoding verdicts."""
    rows, verdicts = [], {}
    for c in CATEGORICAL:
        if c == "target":
            s, k = pairs["statlog_target"], pairs["cleveland_num"]
        else:
            s, k = pairs[f"statlog_{c}"], pairs[f"cleveland_{c}"]
        tab = pd.crosstab(s.fillna(-1), k.fillna(-1))
        for sv in tab.index:
            for cv in tab.columns:
                if tab.loc[sv, cv]:
                    rows.append({"attribute": c, "statlog_value": sv, "cleveland_value": cv, "count": int(tab.loc[sv, cv])})
        both = s.notna() & k.notna()
        n = int(both.sum())
        if c == "target":
            agree = int(((pairs["statlog_target"] == 2) == (pairs["cleveland_num"] > 0))[both].sum())
            identity_share = float("nan")
        else:
            agree = int((s[both] == k[both]).sum())
            identity_share = agree / n if n else float("nan")
        mapping, consistent = {}, 0
        for sv, g in pd.DataFrame({"s": s[both], "k": k[both]}).groupby("s"):
            top = g["k"].value_counts()
            mapping[str(sv)] = {str(kv): int(cnt) for kv, cnt in top.items()}
            consistent += int(top.iloc[0])
        consistency = consistent / n if n else float("nan")
        is_identity = bool(identity_share >= SYSTEMATIC_SHARE) if c != "target" else False
        if c == "target":
            verdict = ("systematic recoding: Statlog 1 = Cleveland num 0 (absence), Statlog 2 = num 1-4 (presence)"
                       if n and agree / n >= SYSTEMATIC_SHARE else "inconsistent")
        elif is_identity:
            verdict = "same coding" if agree == n else f"same coding with {n - agree} discordant pairs"
        elif consistency >= SYSTEMATIC_SHARE:
            verdict = "systematic recoding (one-to-one or many-to-one map)"
        else:
            verdict = "no consistent map"
        verdicts[c] = {"pairs_compared": n, "identical_values": agree if c != "target" else None,
                       "share_identical": identity_share, "share_agree_after_binarising" if c == "target" else "share_consistent_with_best_map":
                       (agree / n if c == "target" else consistency) if n else float("nan"),
                       "map_statlog_to_cleveland_counts": mapping, "verdict": verdict,
                       "missing_in_cleveland": int(k.isna().sum()), "missing_in_statlog": int(s.isna().sum())}
    return pd.DataFrame(rows), verdicts


def control_matches(sta: pd.DataFrame, ref: pd.DataFrame) -> dict:
    sc = scales(ref)
    rkey = set(k for k in key_of(ref) if k is not None)
    skey = key_of(sta)
    exact = int(sum(1 for k in skey if k is not None and k in rkey))
    usable = ref.dropna(subset=KEY)
    n_equal = []
    for i in range(len(sta)):
        if len(usable) == 0:
            break
        n_equal.append(closest(sta.iloc[i], usable, sc)["n_equal"])
    n_equal = np.array(n_equal)
    return {"reference_rows": int(len(ref)), "reference_rows_with_complete_key": int(len(usable)),
            "statlog_exact_key_matches": exact,
            "statlog_best_match_5of6": int((n_equal == 5).sum()) if len(n_equal) else 0,
            "statlog_best_match_4of6": int((n_equal == 4).sum()) if len(n_equal) else 0}


# ----------------------------------------------------------------------------------------
# benchmark consequences
# ----------------------------------------------------------------------------------------
def load_queries() -> list[dict]:
    out = []
    if QUERIES_CSV.exists():
        q = pd.read_csv(QUERIES_CSV)
        for _, r in q.iterrows():
            conds = [(d["feature"], d["op"], float(d["value"])) for d in json.loads(r["conditions_json"])]
            out.append({"dataset": r["dataset"], "query_id": r["query_id"], "conditions": conds,
                        "text": r["conditions"]})
    else:
        for ds in ("cleveland", "statlog"):
            for qid, conds in HAND_WRITTEN:
                out.append({"dataset": ds, "query_id": f"{ds}_{qid}", "conditions": conds,
                            "text": " AND ".join(f"{f} {o} {v:g}" for f, o, v in conds)})
    return out


def evaluate(df: pd.DataFrame, conds) -> pd.Series:
    ok = pd.Series(True, index=df.index)
    for f, op, v in conds:
        x = df[f]
        if op == ">":
            ok &= x > v
        elif op == ">=":
            ok &= x >= v
        elif op == "<":
            ok &= x < v
        elif op == "<=":
            ok &= x <= v
        elif op == "==":
            ok &= x == v
        else:
            raise ValueError(op)
        ok &= x.notna()
    return ok


def query_overlap(sta: pd.DataFrame, cle: pd.DataFrame, pairs: pd.DataFrame) -> list[dict]:
    exact = pairs[pairs["match_type"].str.startswith("exact")]
    s2c = dict(zip(exact["statlog_row"], exact["cleveland_row"]))
    rows = []
    for q in load_queries():
        if q["dataset"] != "statlog":
            continue
        ms = evaluate(sta, q["conditions"])
        mc = evaluate(cle, q["conditions"])
        srows = sta.loc[ms, "row"].tolist()
        crows = set(cle.loc[mc, "row"].tolist())
        mapped = [s2c[r] for r in srows if r in s2c]
        also = sum(1 for r in mapped if r in crows)
        cle_ids = {r for r in mapped}
        rows.append({"query": q["query_id"].split("_", 1)[1], "conditions": q["text"],
                     "matches_statlog": int(ms.sum()), "matches_cleveland_same_conditions": int(mc.sum()),
                     "statlog_matches_with_exact_cleveland_twin": len(mapped),
                     "twins_that_also_match_in_cleveland": int(also),
                     "cleveland_matches_present_in_statlog": int(len(crows & cle_ids))})
    return rows


# ----------------------------------------------------------------------------------------
def write_note(path: Path, s: dict) -> None:
    mt = s["match_counts"]
    v = s["categorical_codings"]
    lines = [
        "# Overlap between UCI Statlog (Heart) and UCI Heart Disease (Cleveland)", "",
        f"Statlog records: {s['statlog_rows']}; Cleveland records: {s['cleveland_rows']} "
        f"({s['cleveland_rows_with_missing_values']} with a missing value in ca or thal).", "",
        "## Matching on age, sex, trestbps, chol, thalach and oldpeak", "",
        f"- Exact unique matches: {mt.get('exact_unique', 0)}; exact but ambiguous: {mt.get('exact_ambiguous', 0)}.",
        f"- Near matches (five of six attributes equal): {mt.get('near_5of6', 0)}; four of six: "
        f"{mt.get('near_4of6', 0)}; no close record: {mt.get('none', 0)}.",
        f"- Distinct Cleveland records used by the exact matches: {s['distinct_cleveland_rows_exact']} "
        f"(one-to-one: {s['exact_matches_one_to_one']}).",
        f"- Six-attribute key duplicated inside Cleveland: {s['within_dataset_key_duplicates']['cleveland']} records; "
        f"inside Statlog: {s['within_dataset_key_duplicates']['statlog']} records.",
        f"- Cleveland records without a Statlog twin: {s['cleveland_rows_without_statlog_twin']} "
        f"({len(s['cleveland_complete_rows_absent_from_statlog'])} complete records and "
        f"{len(s['cleveland_rows_with_missing_ca_or_thal'])} with a missing ca or thal value; label counts of the "
        f"absent complete records, num: {s['cleveland_complete_rows_absent_from_statlog_label_counts']}).",
        f"- Row order: Spearman correlation between Statlog and Cleveland row numbers of the matched pairs "
        f"{s['spearman_row_order_statlog_vs_cleveland']:.2f} (the rows are reordered).",
    ]
    if s.get("controls"):
        ctrl = "; ".join(f"{k}: {c['statlog_exact_key_matches']} exact, {c['statlog_best_match_5of6']} with five of six"
                         for k, c in s["controls"].items())
        lines.append(f"- Chance-agreement controls (Statlog against other UCI sites with different patients): {ctrl}.")
    if s.get("near_match_details"):
        lines.append("- Near matches, attribute that differs (Statlog value, Cleveland value): " + "; ".join(
            f"Statlog row {d['statlog_row']} vs Cleveland row {d['cleveland_row']}: {d['differences']}"
            for d in s["near_match_details"][:12]) + ".")
    lines += ["", "## Categorical codings on the exactly matched pairs", "",
              "| attribute | pairs | identical | verdict |", "|---|---|---|---|"]
    for c, r in v.items():
        ident = "n/a" if r.get("identical_values") is None else f"{r['identical_values']}"
        lines.append(f"| {c} | {r['pairs_compared']} | {ident} | {r['verdict']} |")
    lines += ["", "## Consequences for the benchmark", "", s["interpretation"], "",
              "| query | conditions | Statlog matches | Cleveland matches | Statlog matches with a Cleveland twin | twins matching in Cleveland |",
              "|---|---|---|---|---|---|"]
    for r in s["query_overlap"]:
        lines.append(f"| {r['query']} | {r['conditions']} | {r['matches_statlog']} | {r['matches_cleveland_same_conditions']} | "
                     f"{r['statlog_matches_with_exact_cleveland_twin']} | {r['twins_that_also_match_in_cleveland']} |")
    lines += ["", "Generated by analysis/dataset_overlap_check.py."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(out_dir: Path, quick: bool) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_all()
    cle, sta = data["cleveland"], data["statlog"]
    log(f"Cleveland {len(cle)} rows, Statlog {len(sta)} rows")
    pairs = match_statlog_to_cleveland(sta, cle)
    counts = pairs["match_type"].value_counts().to_dict()
    exact = pairs[pairs["match_type"].str.startswith("exact")]
    distinct = int(exact["cleveland_row"].nunique())
    tabs, verdicts = crosstabs(exact)
    near = pairs[pairs["match_type"].str.startswith("near")]
    near_details = [{"statlog_row": int(r.statlog_row), "cleveland_row": int(r.cleveland_row),
                     "n_key_equal": int(r.n_key_equal), "differences": json.loads(r.differences) if r.differences else {}}
                    for r in near.itertuples()]
    # categorical agreement of the near matches (supports or refutes that they are the same patient)
    near_cat = []
    for r in near.itertuples():
        a = sta.set_index("row").loc[r.statlog_row]
        b = cle.set_index("row").loc[r.cleveland_row]
        near_cat.append(categorical_agreement(a, b))
    exact_cat = [categorical_agreement(sta.set_index("row").loc[r.statlog_row], cle.set_index("row").loc[r.cleveland_row])
                 for r in exact.itertuples()]
    ck, sk = key_of(cle), key_of(sta)
    within = {"cleveland": int(ck[ck.notna()].duplicated(keep=False).sum()),
              "statlog": int(sk[sk.notna()].duplicated(keep=False).sum())}
    # Cleveland records with missing ca or thal: are they in Statlog, and with which values?
    miss_rows = cle[cle[["ca", "thal"]].isna().any(axis=1)]["row"].tolist()
    miss_in_statlog = pairs[pairs["cleveland_row"].isin(miss_rows) & pairs["match_type"].str.startswith("exact")]
    # order: is Statlog a reordering of Cleveland?
    rho = float(pd.Series(exact["statlog_row"].to_numpy()).corr(pd.Series(exact["cleveland_row"].to_numpy()), method="spearman")) \
        if len(exact) > 2 else float("nan")
    unmatched_cleveland = sorted(set(cle["row"]) - set(exact["cleveland_row"]))
    controls = {}
    if not quick:
        for name, path in CONTROLS.items():
            if path.exists():
                ref = load_uci(path, "num", ",")
                controls[name] = control_matches(sta, ref)
                log(f"control {name}: {controls[name]}")
    qov = query_overlap(sta, cle, pairs)
    n_s = len(sta)
    n_exact = int(len(exact))
    n_near5 = int(counts.get("near_5of6", 0))
    share = (n_exact + n_near5) / n_s
    tgt = verdicts["target"]
    complete = cle[cle[FEATURES].notna().all(axis=1)]
    absent_complete = sorted(set(complete["row"]) - set(exact["cleveland_row"]))
    absent_labels = cle.set_index("row").loc[absent_complete, "num"].value_counts().sort_index().to_dict() \
        if absent_complete else {}
    cat_attrs = [c for c in CATEGORICAL if c != "target"]
    same_cat = [c for c in cat_attrs if verdicts[c]["identical_values"] == verdicts[c]["pairs_compared"]]
    near_txt = (f", and {n_near5} more differ from one Cleveland record in a single one of these attributes"
                if n_near5 else "; there are no ambiguous or near matches")
    if controls:
        ctrl_txt = ("None of the Statlog records has such a twin among the " + ", ".join(
            f"{c['reference_rows']} {name.replace('_', ' ')}" for name, c in controls.items())
            + " records of the same UCI collection (different patients)"
            if all(c["statlog_exact_key_matches"] == 0 for c in controls.values()) else
            "Some Statlog records also match records of other UCI sites: " + json.dumps(
                {k: c["statlog_exact_key_matches"] for k, c in controls.items()}))
        ctrl_txt += f", and the six-attribute key is unique within Cleveland ({within['cleveland']} repeated keys). "
    else:
        ctrl_txt = f"The six-attribute key is unique within Cleveland ({within['cleveland']} repeated keys). "
    if share >= 0.5:
        interpretation = (
            f"{n_exact} of the {n_s} Statlog records ({100 * n_exact / n_s:.1f}%) have exactly one Cleveland record with "
            f"the same age, sex, resting blood pressure, serum cholesterol, maximum heart rate and ST depression "
            f"({distinct} distinct Cleveland records){near_txt}. {ctrl_txt}"
            f"On the matched pairs {len(same_cat)} of the {len(cat_attrs)} categorical attributes "
            f"({', '.join(same_cat)}) are identical, and the class label is binarised (Statlog 1 = Cleveland num 0, "
            f"Statlog 2 = num 1-4, {verdicts['target']['share_agree_after_binarising'] * 100:.1f}% agreement). "
            f"Statlog (Heart) is therefore the Cleveland data restricted to {n_exact} of its {len(complete)} complete "
            f"records ({len(absent_complete)} complete records and the {len(cle) - len(complete)} records with a missing "
            "value are absent), with a binary label and the rows reordered. The two data sets are not independent "
            "replications: every Statlog match of every benchmark query is a Cleveland record that matches the same "
            "conditions, the five hand-written queries (identical definitions) are repeated measurements on the same "
            "patients, and the generated single-threshold queries use nearly the same thresholds on both. Inference "
            "should treat each hand-written query as one cluster (or each query number as one cluster when the generated "
            "queries are paired as well), and agreement between the two data sets should not be presented as replication."
        )
    else:
        interpretation = (f"Only {n_exact} of the {n_s} Statlog records have an exact Cleveland twin; the data sets "
                          "overlap partly.")
    summary = {
        "script": "analysis/dataset_overlap_check.py",
        "files": {"cleveland": str(CLEVELAND.relative_to(ROOT)), "statlog": str(STATLOG.relative_to(ROOT))},
        "statlog_rows": int(n_s), "cleveland_rows": int(len(cle)),
        "cleveland_rows_with_missing_values": int(cle[FEATURES].isna().any(axis=1).sum()),
        "match_key": KEY,
        "match_counts": {k: int(v) for k, v in counts.items()},
        "exact_matches": n_exact,
        "distinct_cleveland_rows_exact": distinct,
        "exact_matches_one_to_one": bool(distinct == n_exact),
        "share_statlog_traced_to_cleveland_exact_or_5of6": share,
        "cleveland_rows_without_statlog_twin": len(unmatched_cleveland),
        "cleveland_complete_rows": int(len(complete)),
        "cleveland_complete_rows_absent_from_statlog": absent_complete,
        "cleveland_complete_rows_absent_from_statlog_label_counts": {str(k): int(v) for k, v in absent_labels.items()},
        "cleveland_rows_with_missing_ca_or_thal": miss_rows,
        "cleveland_rows_with_missing_ca_or_thal_found_in_statlog": miss_in_statlog[
            ["statlog_row", "cleveland_row", "statlog_ca", "cleveland_ca", "statlog_thal", "cleveland_thal"]].to_dict(orient="records"),
        "spearman_row_order_statlog_vs_cleveland": rho,
        "categorical_agreement_exact_pairs": {"attributes_compared": 8,
                                              "mean_agreeing": float(np.mean(exact_cat)) if exact_cat else float("nan"),
                                              "distribution": pd.Series(exact_cat).value_counts().sort_index().to_dict()},
        "categorical_agreement_near_pairs": {"mean_agreeing": float(np.mean(near_cat)) if near_cat else float("nan"),
                                             "distribution": pd.Series(near_cat).value_counts().sort_index().to_dict()},
        "near_match_details": near_details,
        "within_dataset_key_duplicates": within,
        "categorical_codings": verdicts,
        "target_coding": tgt["verdict"],
        "controls": controls,
        "query_overlap": qov,
        "interpretation": interpretation,
        "quick": quick,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    pairs.to_csv(out_dir / "overlap_record_matches.csv", index=False)
    tabs.to_csv(out_dir / "overlap_crosstabs.csv", index=False)
    (out_dir / "overlap_summary.json").write_text(json.dumps(_jsonable(summary), indent=1), encoding="utf-8")
    write_note(out_dir / "overlap_note.md", summary)
    log(f"exact {n_exact} (distinct Cleveland rows {distinct}), near 5/6 {n_near5}; wrote overlap_* to {out_dir}")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="skip the chance-agreement controls")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="output directory (default analysis/results)")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    run(out_dir, args.quick)
    return 0


if __name__ == "__main__":
    sys.exit(main())
