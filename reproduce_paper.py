"""Rebuild the manuscript's result-level tables and figures from a local research archive."""

import argparse
import importlib.util
import json
from pathlib import Path

from replay_grocery import load_trace, summarize


PACKAGE = Path(__file__).resolve().parent
BOUNDS = "STRUCTURAL_IDENTIFIABILITY_V4/09_historical_experiments"
DIAGNOSIS = "STRUCTURAL_IDENTIFIABILITY_V4/07_diagnostic_protocol"
V3 = "STORE-MIND-FINAL-V3/results/v3"
JOURNAL = "STORE-MIND-FINAL-JOURNAL/results"
CASE = V3 + "/cases/dunnhumby_test_TIFU_fixed_e0_nested_native_"
REQUIRED = (
    BOUNDS + "/per_query_bounds.parquet", BOUNDS + "/bounds_summary.csv",
    BOUNDS + "/b100_observed_regret.csv", DIAGNOSIS + "/per_query.csv", DIAGNOSIS + "/summary.csv",
    CASE + ".npz", CASE + ".parquet", V3 + "/reversal_frontiers.csv", V3 + "/main_results.csv",
    "V8_FINAL_JOURNAL/05_frozen_data_reanalysis/matching_summary.csv",
    "research_upgrade/experiments/multi_initial_summary.csv",
    "research_upgrade/experiments/permission_control_summary.csv",
    "research_upgrade/experiments/prospective_queries.parquet",
    "STORE-MIND-FINAL-V4/results/realization_gap_results.csv",
    "STORE-MIND-FINAL-REVISION/results/harmonized_query_capacities.parquet",
    JOURNAL + "/lastfm_replay/lastfm_queries.parquet", JOURNAL + "/online_retail_query_results.csv",
)
RAW = ("STORE-MIND/data/raw/transaction_data.csv", V3 + "/ranks/test_TIFU.npz")
LABELS = {
    "Capacity (Recall points)": "Capacity (pp)",
    "X minus W (Recall points)": "X minus W (pp)",
    "Mean width (Recall points)": "Identification width (pp)",
    "Identification width (Recall points)": "Identification width (pp)",
    "Added capacity (Recall points)": "Added capacity (pp)",
    "Headroom (Recall points)": "Headroom (pp)",
    "Gain (Recall points)": "Recall gain (pp)",
}


def load(path, name, labels=None):
    path = PACKAGE / path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    source = path.read_text(encoding="utf-8")
    for original, replacement in (labels or {}).items():
        source = source.replace(original, replacement)
    exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


def reproduce(archive, output, check_raw):
    for directory in ("tables", "figures", "delivery"):
        (output / directory).mkdir()

    audit = load("V8_FINAL_JOURNAL/v8_audit/recompute.py", "numeric_checks")
    audit.ROOT = archive
    audit.V3 = archive / V3
    audit.STRUCTURE = archive / "STRUCTURAL_IDENTIFIABILITY_V4"
    audit.HIST = archive / BOUNDS
    audit.CASE = archive / CASE
    audit.RESULTS = archive / "V8_FINAL_JOURNAL/05_frozen_data_reanalysis"

    evidence = load("V9_FINAL_JOURNAL_MASTER/audit/generate_evidence.py", "tables")
    evidence.ROOT = archive
    evidence.HIST = archive / BOUNDS
    evidence.V3 = archive / V3
    evidence.V9 = evidence.TEX = output
    evidence.numbers(audit=audit, check_raw=check_raw)

    ranked = load("V10_PUBLICATION/06_verified_results/recompute.py", "ranked_lists")
    ranked.ROOT, ranked.HIST, ranked.OUT = archive, archive / BOUNDS, output
    ranked.matched_and_models(evidence)

    replay = load("V11_FINAL/03_frozen_data_analysis/replay.py", "statistical_replay", LABELS)
    replay.ROOT, replay.OUT, replay.V11 = archive, output, output
    _, _, widths = replay.ceilings_and_retail(evidence.table)
    replay.matched_report()
    replay.support_and_bootstrap(widths)

    draw = load("V8_FINAL_JOURNAL/09_figures_tables/figures.py", "render_figures", LABELS)
    draw.ROOT, draw.MANUSCRIPT = archive, output
    save = draw.save

    def save_paper_plot(fig, name):
        if name == "intervals":
            draw.plt.close(fig)  # The later version places endpoints and widths in separate panels.
            return
        paper_units = {"support", "levels", "realization", "diagnostics"}
        save(fig, f"units_{name}" if name in paper_units else name)

    draw.save = save_paper_plot
    draw.drawing()
    draw.archive_figures()
    draw.save = lambda fig, name: save(fig, f"units_{name}")
    replay.redraw(draw)

    schematic = load("V12_FINAL/01_revision/draw_figure2a.py", "workflow_schematic")
    schematic.FIGURES = output / "figures"
    schematic.draw()

    grocery = summarize(*load_trace((archive / CASE).with_suffix(".npz"),
                                    (archive / CASE).with_suffix(".parquet")))
    summary = {"grocery_support": grocery, "raw_grocery_checked": check_raw,
               "figure_count": len(list((output / "figures").glob("*.pdf")))}
    (output / "REPLAY_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Rebuilt tables, statistical results and {summary['figure_count']} figures in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path, help="Root containing the authorized archives.")
    parser.add_argument("--output", required=True, type=Path, help="New directory for derived files.")
    parser.add_argument("--raw-grocery", action="store_true", help="Also rerun the original transaction audit.")
    args = parser.parse_args()
    archive = args.archive_root.resolve()
    output = args.output.resolve()
    needed = REQUIRED + RAW if args.raw_grocery else REQUIRED
    missing = [name for name in needed if not (archive / name).is_file()]
    if missing:
        parser.error("Missing authorized inputs:\n  " + "\n  ".join(missing))
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"Output already exists. Choose a new directory: {output}")
    reproduce(archive, output, args.raw_grocery)


if __name__ == "__main__":
    main()
