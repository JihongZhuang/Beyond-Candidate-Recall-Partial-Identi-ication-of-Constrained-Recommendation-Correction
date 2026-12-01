"""Replay Supplement S9 using the archived fixed-head counts or a toy cohort."""

import argparse
import json
from pathlib import Path

import numpy as np


def hit_delta(fr, fe, nr, ne):
    edits = np.arange(1, 11)
    within = np.minimum((np.minimum(fr, nr) + np.minimum(fe, ne))[..., None], edits)
    cross = np.minimum(np.maximum(np.minimum(fr, ne), np.minimum(fe, nr))[..., None], edits)
    return cross - within


def load_trace(trace, counts):
    with np.load(trace, allow_pickle=False) as archive:
        depths = archive["budgets"].tolist()
        targets = archive["targets"]
        hits = archive["changes"].astype(np.int64)
        users = archive["users"] if counts else None
    if hits.shape[:2] != (len(targets), len(depths)) or hits.shape[2:] != (5, 11):
        raise ValueError("Expected the V3 fixed-head trace with five families and edit caps 0–10.")
    delta = hits[:, :, 2, 1:] - hits[:, :, 0, 1:]
    if counts:
        import pandas as pd

        table = pd.read_parquet(counts, columns=["user", "budget", "fp_r", "fp_e", "fn_r", "fn_e"])
        if len(table) != len(targets) * len(depths):
            raise ValueError("The count table and trace must cover the same household–depth grid.")
        aligned = table.pivot(index="user", columns="budget").reindex(index=users)
        fr, fe, nr, ne = [aligned[name].loc[:, depths].to_numpy() for name in ("fp_r", "fp_e", "fn_r", "fn_e")]
        if not (np.all(fr == fr[:, :1]) and np.all(fe == fe[:, :1])):
            raise ValueError("Donor error counts must be fixed across candidate depths.")
        if not np.array_equal(hit_delta(fr, fe, nr, ne), delta):
            raise ValueError("Capacities computed from counts differ from the archived hit differences.")
    return depths, targets, delta


def bootstrap(values, seed):
    random = np.random.default_rng(seed)
    means = np.concatenate([
        values[random.integers(len(values), size=(100, len(values)))].mean(axis=1)
        for _ in range(40)
    ])
    return np.quantile(means, [0.025, 0.975]).tolist()


def summarize(depths, targets, delta):
    if len(targets) == 0 or np.any(targets <= 0):
        raise ValueError("This replay requires a nonempty cohort with positive target counts.")
    b100, full = depths.index(100), depths.index(0)
    signs = np.sign(delta.sum(axis=2))
    path_switch = (np.maximum.accumulate(signs < 0, axis=1) & (signs > 0)).any(axis=1)
    averages = 100 * delta.mean(axis=2) / targets[:, None]
    fixed = 100 * delta[:, :, 4] / targets[:, None]
    shifts = averages[:, full] - averages[:, b100]
    fixed_shifts = fixed[:, full] - fixed[:, b100]
    return {
        "households": len(targets),
        "budget_averaged_b100_pp": float(averages[:, b100].mean()),
        "budget_averaged_full_pp": float(averages[:, full].mean()),
        "budget_averaged_shift_pp": float(shifts.mean()),
        "budget_averaged_shift_ci95_pp": bootstrap(shifts, 3401),
        "fixed_five_shift_pp": float(fixed_shifts.mean()),
        "fixed_five_shift_ci95_pp": bootstrap(fixed_shifts, 3411),
        "path_switches": int(path_switch.sum()),
        "endpoint_switches": int(((signs[:, b100] < 0) & (signs[:, full] > 0)).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Use two invented households.")
    mode.add_argument("--trace", type=Path, help="Path to an authorized archived V3 support NPZ.")
    parser.add_argument("--counts", type=Path, help="Optional matched Parquet table for an independent hit check.")
    args = parser.parse_args()
    if args.counts and not args.trace:
        parser.error("--counts requires --trace")
    if args.demo:
        d = hit_delta(np.array([[4, 4], [2, 2]]), np.zeros((2, 2), dtype=int),
                      np.array([[1, 1], [1, 1]]), np.array([[0, 4], [0, 1]]))
        result = summarize([100, 0], np.array([5, 3]), d)
        assert result["endpoint_switches"] == result["path_switches"] == 1
    else:
        result = summarize(*load_trace(args.trace, args.counts))
    print(json.dumps({"synthetic_demo": args.demo, "checked_against_count_table": bool(args.counts), **result}, indent=2))


if __name__ == "__main__":
    main()
