"""Recompute the V8 headline claims from source transactions and archived rows."""

import csv
from pathlib import Path
import json

import numpy as np
import pandas as pd


V8 = Path(__file__).resolve().parents[1]
ROOT = V8.parent
V3 = ROOT / "STORE-MIND-FINAL-V3/results/v3"
STRUCTURE = ROOT / "STRUCTURAL_IDENTIFIABILITY_V4"
HIST = STRUCTURE / "09_historical_experiments"
CASE = V3 / "cases/dunnhumby_test_TIFU_fixed_e0_nested_native_"
RESULTS = V8 / "05_frozen_data_reanalysis"
CHECKS = []


def record(metric, observed, expected, source, protocol, precision=None):
    if precision is None:
        assert observed == expected, (metric, observed, expected)
    else:
        assert round(float(observed), precision) == expected, (metric, observed, expected)
    CHECKS.append((metric, observed, expected, str(source.relative_to(ROOT)), protocol, "VERIFIED"))


def unavailable(metric, source, protocol):
    CHECKS.append((metric, "", "", str(source.relative_to(ROOT)), protocol, "UNVERIFIED"))


def bootstrap(values, seed, blocks):
    random = np.random.default_rng(seed)
    samples = np.concatenate([
        values[random.integers(len(values), size=(100, len(values)))].mean(axis=1)
        for _ in range(blocks)
    ])
    return np.quantile(samples, [0.025, 0.975])


def identification():
    source = HIST / "per_query_bounds.parquet"
    raw = pd.read_parquet(source, filters=[
        ("support", "==", "B100"), ("edit_budget", "==", 5), ("scope", "==", "X2")
    ])
    levels = raw.loc[raw.base.isin(["historical native", "TIFU"])].copy()
    assert levels.targets.min() >= 1
    assert (levels.lower_bound <= levels.observed_capacity).all()
    assert (levels.observed_capacity <= levels.upper_bound).all()
    levels["normalized"] = (levels.upper_bound - levels.lower_bound) / levels.targets
    np.testing.assert_allclose(levels.normalized, levels.normalized_width, atol=1e-12)
    z0 = levels[levels.information_level == "Z0"]
    record("Six-task total", len(z0), 10906, source, "one B100 Z0 X2 row per task user, m=5")
    expectations = {
        "dunnhumby": (2129, 4.45), "MovieLens-1M": (925, 6.63),
        "Retailrocket_view": (6606, 0.0), "FoodAPS": (304, 0.24),
        "Last.fm": (398, 6.29), "Online Retail II": (544, 15.09)
    }
    archived = pd.read_csv(HIST / "bounds_summary.csv")
    for task, (users, width) in expectations.items():
        part = z0[z0.dataset == task]
        assert not part.user.duplicated().any()
        record(f"{task} task users", len(part), users, source, "Z0, B100, X2, m=5")
        record(f"{task} mean identification width", 100*part.normalized.mean(),
               width, source, "Recall points, full target denominator", 2)
        frozen = archived.query("dataset==@task and support=='B100' and m==5 and level=='Z0' and scope=='X2'")
        frozen = frozen[frozen.base.isin(part.base.unique())].iloc[0]
        lo, hi = bootstrap(part.normalized.to_numpy(), 764329, 100)
        np.testing.assert_allclose((lo, hi), (frozen.lo, frozen.hi), atol=1e-12)
        record(f"{task} 95% CI on mean width", f"{100*lo:.2f} to {100*hi:.2f}",
               f"{100*frozen.lo:.2f} to {100*frozen.hi:.2f}", source, "10,000 user resamples")
    for task, width in {"dunnhumby": 4.44, "Online Retail II": 14.95}.items():
        z1 = levels.query("dataset==@task and information_level=='Z1'")
        record(f"{task} Z1 width", 100*z1.normalized.mean(), width, source, "B100, m=5, X2", 2)
    counts = RESULTS / "matching_summary.csv"
    z1 = pd.read_csv(counts).query("support=='B500' and state=='Z1'").iloc[0]
    for field, value in {"repeated_strata": 68, "matched_households": 163,
                         "heterogeneous_strata": 2, "opposite_priority_strata": 2}.items():
        record(f"Exact Z1 {field}", int(z1[field]), value, counts,
               "TIFU B500, X2, m=5; both inventories and complete donor errors")


def support():
    source = CASE.with_suffix(".npz")
    with np.load(source) as data:
        changes, budgets, targets = data["changes"], data["budgets"], data["targets"]
    contrast = changes[:, :, 2, 1:].astype(int)-changes[:, :, 0, 1:].astype(int)
    sign = np.sign(contrast.sum(axis=-1))
    seen_within = np.maximum.accumulate(sign < 0, axis=1)
    switched = (seen_within & (sign > 0)).any(axis=1)
    start = list(budgets).index(100)
    end = list(budgets).index(0)
    endpoints = (sign[:, start] < 0) & (sign[:, end] > 0)
    assert (switched | ~endpoints).all()
    record("Strict ordered path W to X", int(switched.sum()), 534, source, "budget average 1--10")
    record("Strict B100/full endpoints", int(endpoints.sum()), 433, source, "same households and edit budget average")
    for name, diff, seed, exp in (
        ("Budget average",contrast.mean(axis=-1),3401,(-12.70,16.06,28.76,27.27,30.22)),
        ("Five edits",contrast[:,:,4],3411,(-13.57,16.97,30.54,28.96,32.09)),
    ):
        values = 100*diff/targets[:,None]
        paired = values[:,end]-values[:,start]
        lo, hi = bootstrap(paired, seed, 40)
        for metric, got, want in zip(
            ("B100","Full","Paired shift","95% low","95% high"),
            (values[:,start].mean(),values[:,end].mean(),paired.mean(),lo,hi),exp,strict=True
        ):
            record(f"{name} {metric}", got, want, source,
                   f"exclusive X minus W, 4,000 paired resamples, seed {seed}", 2)
    unavailable("V7 printed fixed-five interval [29.01,32.12]", V3/"main_results.csv",
                "no matching registered bootstrap; V8 reports the verified harmonized 95% interval [28.96,32.09]")


def raw_grocery():
    source = ROOT / "STORE-MIND/data/raw/transaction_data.csv"
    d = pd.read_csv(source, usecols=["DAY", "PRODUCT_ID", "QUANTITY", "household_key", "BASKET_ID"])
    d = d[d.QUANTITY > 0]
    catalogue = set(d.loc[d.DAY.le(426), "PRODUCT_ID"])
    record("Legal catalogue from raw transactions", len(catalogue), 70413, source, "positive quantities, day <= 426")
    ranks_file = V3/"ranks/test_TIFU.npz"
    with np.load(ranks_file) as z:
        ranks = z["joint"]
    cases = pd.read_parquet(CASE.with_suffix(".parquet"))
    by_user = {k: g.set_index("budget") for k, g in cases.groupby("user", sort=False)}
    with np.load(CASE.with_suffix(".npz")) as z:
        ordered = z["users"]
    assert len(ranks) == len(ordered) == len(by_user)
    baskets = dict(iter(d.groupby("household_key", sort=False)))
    complete_z1 = {}
    all_b100 = 0
    for user, archive in zip(ordered, ranks, strict=True):
        target = by_user[user]
        row = target.loc[0]
        hist = baskets[user]
        test = hist[hist.DAY.gt(568)].sort_values(["DAY", "BASKET_ID"])
        assert int(test.iloc[0].DAY) == row.time
        assert 426 <= row["asof"] < row.time
        actual = set(test.loc[test.BASKET_ID == test.iloc[0].BASKET_ID, "PRODUCT_ID"])
        seen = set(hist.loc[hist.DAY.le(row["asof"]), "PRODUCT_ID"]) & catalogue
        assert len(actual) == row.targets and len(actual & seen) == row.true_repeat
        assert len(seen) == row.repeat_legal and row.pool_size == len(catalogue)
        pool = set(map(int, archive[:100]))
        head = set(map(int, archive[:10]))
        assert len(head) == 10 and len(pool) == 100 and pool <= catalogue
        r100 = target.loc[100]
        assert len(head & actual) == r100.initial_hits
        assert len(pool & actual & seen) == r100.target_repeat_hits
        assert len((pool & actual) - seen) == r100.target_explore_hits
        assert len((head & seen) - actual) == r100.fp_r
        assert len((head - seen) - actual) == r100.fp_e
        assert len(actual & seen) == row.target_repeat_hits
        assert len((actual & catalogue) - seen) == row.target_explore_hits
        shortlist = set(map(int, archive[:500]))
        assert len(shortlist) == 500 and shortlist <= catalogue
        tail = shortlist - head
        errors = head - actual
        f = len(errors & seen), len(errors - seen)
        misses = tail & actual
        n = len(misses & seen), len(misses - seen)
        a = len(head & seen), len(head - seen)
        u = len(tail & seen), len(tail - seen)
        key = (len(actual),len(head & actual),len(shortlist & actual),a,u,f)
        within = min(5,min(f[0],n[0])+min(f[1],n[1]))
        cross = min(5,max(min(f[0],n[1]),min(f[1],n[0])))
        x2 = min(5,min(f[0],n[1])+min(f[1],n[0]))
        complete_z1.setdefault(key,[]).append((x2,int(np.sign(cross-within))))
        all_b100 += 1
    record("Raw grocery chronology, labels and candidate membership", all_b100, 2129, source,
           "raw baskets and cutoff-based catalogue, archived TIFU B100 IDs and full-support counts")
    repeated = [v for v in complete_z1.values() if len(v)>1]
    different = [v for v in repeated if len({x[0] for x in v})>1]
    for name, got, want in [
        ("Repeated strata",len(repeated),68), ("Matched households",sum(map(len,repeated)),163),
        ("Different X2",len(different),2),
        ("Strict opposite priorities",sum({x[1] for x in v}=={-1,1} for v in different),2)
    ]:
        record(f"Raw grocery full Z1 {name}",got,want,source,"B500 TIFU IDs joined to raw target and warm history")
    unavailable("Upstream raw-label and ranking provenance of all five non-grocery tasks", HIST/"per_query_bounds.parquet",
                "archived query denominators and reported splits audited; no end-to-end training run")


def diagnosis():
    source = STRUCTURE/"07_diagnostic_protocol/per_query.csv"
    q = pd.read_csv(source)
    assert len(q) == 2129 and q.user.nunique() == 2129
    assert (q.G == q["add"] - q["drop"]).all()
    assert (q.r - q.G == q.unused + q.selection).all()
    np.testing.assert_allclose(q.retrieval + q.permissions + q.budget, q.avg_R + q.avg_A + q.avg_M)
    for name, got, value, precision in [
        ("Initial Recall", q.initial_recall.mean(), 15.77, 2),
        ("Candidate recall", q.candidate_recall.mean(), 32.12, 2),
        *[(k, (q[k]/q.targets).mean(),v,p) for k,v,p in [
            ("r",.78,2),("G",-.0202,4),("release_R",37.83,2),("release_A",14.23,2),
            ("release_M",.0022,4),("realization",.7966,4),("unused",.7474,4),
            ("selection",.0492,4),("add",.0055,4),("drop",.0257,4),
            ("retrieval",44.78,2),("permissions",14.67,2),("budget",0.00,2),
            ("avg_R",40.73,2),("avg_A",15.28,2),("avg_M",3.45,2)
        ]]
    ]:
        record(f"B100 diagnosis {name}", 100*got, value, source, "paired household macro, TIFU X2, m=5", precision)
    source = ROOT/"research_upgrade/experiments/prospective_queries.parquet"
    frame = pd.read_parquet(source)
    for policy, expected in [("Native",(0.7764,0.0039,0.04)),("Expected-capacity",(2.9307,0.0039,0.05))]:
        q = frame[frame.method == policy]
        assert len(q) == 2129 and q.user.nunique() == 2129
        for k, got, want, precision in zip(
            ("capacity","gain","edits"),
            (100*q.capacity.mean(),100*q.gain.mean(),q.edits.mean()),expected,(4,4,2),strict=True
        ):
            record(f"{policy} {k}", got, want, source, "exclusive X allocation at B100", precision)


def harmonized():
    source = ROOT/"STORE-MIND-FINAL-REVISION/results/harmonized_query_capacities.parquet"
    q = pd.read_parquet(source)
    numbers = {
        "dunnhumby": (30.54,28.96,32.09),
        "MovieLens-1M": (15.06,13.24,16.95),
        "Retailrocket_view": (8.10,6.83,9.36),
        "FoodAPS": (-1.83,-5.12,1.38),
        "Last.fm": (10.96,6.84,15.24),
        "Online Retail II": (13.49,11.71,15.17),
    }
    for task, expected in numbers.items():
        d = q.query("task==@task and m==5 and scope in ['W','X']").pivot(
            index="user",columns=["scope","support"],values="oracle")
        b = d[("X","B100")]-d[("W","B100")]
        full = d[("X","full")]-d[("W","full")]
        shift = 100*(full-b).to_numpy()
        lo, hi = bootstrap(shift,3411,40)
        for label, got, want in zip(("shift","low","high"),(shift.mean(),lo,hi),expected,strict=True):
            record(f"{task} harmonized {label}",got,want,source,"B100/full, five edits, X minus W",2)
        low_b, high_b = bootstrap(100*b.to_numpy(),3411,40)
        low_full, high_full = bootstrap(100*full.to_numpy(),3411,40)
        category = "Yes" if high_b<0<low_full else "No" if high_full<0 else "Unclear"
        target = "Yes" if task in ("dunnhumby","MovieLens-1M","Retailrocket_view","Last.fm") else "No"
        if task=="FoodAPS":
            record("FoodAPS strict reversal confirmed",str(category=="Yes"),"False",source,"uncertain, no confirmed reversal")
        else:
            record(f"{task} harmonized strict reversal",category,target,source,"nominal endpoint intervals, descriptive secondary analysis")


if __name__ == "__main__":
    identification()
    support()
    raw_grocery()
    diagnosis()
    harmonized()
    math_source = V8/"03_mathematical_verification/verification.json"
    cases = json.loads(math_source.read_text(encoding="utf-8"))["archived_Z2"]
    record("Archived Z2 endpoint pairs", cases["endpoint_pairs"], 278075, math_source, "five per fixed archived contract")
    record("Archived Z2 disagreements", cases["disagreements"], 0, math_source, "independent endpoints")
    v4 = V8/"v8_audit/V4_EXHAUSTIVE_RECHECK.csv"
    grid = pd.read_csv(v4)
    record("Abstract mathematical configurations", int(grid.cases.iloc[0]), 4084101, v4,
           "separate configuration grid, no participant observations")
    record("Abstract mathematical disagreements", int(grid.disagreements.sum()), 0, v4,
           "archived grid and supplementary random checks")
    output = V8/"v8_delivery/08_V8_NUMERICAL_VERIFICATION.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric","recomputed","manuscript_value","source","protocol","status"])
        writer.writerows(CHECKS)
    print(f"{sum(r[-1]=='VERIFIED' for r in CHECKS)} numerical checks. {sum(r[-1]=='UNVERIFIED' for r in CHECKS)} documented provenance gaps.")
