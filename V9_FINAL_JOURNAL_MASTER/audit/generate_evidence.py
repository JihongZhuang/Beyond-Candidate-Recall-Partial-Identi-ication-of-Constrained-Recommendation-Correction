"""Rebuild V9 tables and figures from the same frozen evaluation records."""

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


V9 = Path(__file__).resolve().parents[1]
ROOT = V9.parent
V8 = ROOT/"V8_FINAL_JOURNAL"
TEX = V9/"manuscript"
HIST = ROOT/"STRUCTURAL_IDENTIFIABILITY_V4/09_historical_experiments"
V3 = ROOT/"STORE-MIND-FINAL-V3/results/v3"
TASKS = {
    "dunnhumby":"Complete Journey", "MovieLens-1M":"MovieLens-1M",
    "Retailrocket_view":"Retailrocket", "FoodAPS":"FoodAPS",
    "Last.fm":"Last.fm", "Online Retail II":"Online Retail II",
}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def table(name, caption, alignment, headers, records):
    def row(cells):
        return " & ".join(map(str,cells))+r" \\"

    lines = [
        r"\begin{table}[tbp]\centering\small",
        rf"\caption{{{caption}}}\label{{tab:{name}}}",
        rf"\begin{{tabular}}{{@{{}}{alignment}@{{}}}}\toprule",
        row(headers),r"\midrule",*(row(r) for r in records),
        r"\bottomrule\end{tabular}\end{table}",
    ]
    (TEX/f"tables/{name}.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")


def numbers(audit=None, check_raw=True):
    if audit is None:
        audit = load(V8/"v8_audit/recompute.py","v8_frozen_recheck")
    audit.identification()
    audit.support()
    if check_raw:
        audit.raw_grocery()
    audit.diagnosis()
    audit.harmonized()
    checks = list(audit.CHECKS)
    source = HIST/"per_query_bounds.parquet"
    raw = pd.read_parquet(source, filters=[
        ("support","==","B100"),("edit_budget","==",5),("scope","==","X2")
    ])
    raw = raw.loc[raw.base.isin(["TIFU","historical native"])].copy()
    raw["low"] = raw.lower_bound/raw.targets*100
    raw["upper"] = raw.upper_bound/raw.targets*100
    raw["width"] = (raw.upper_bound-raw.lower_bound)/raw.targets*100
    raw["positive"] = raw.upper_bound>raw.lower_bound
    saved = pd.read_csv(HIST/"bounds_summary.csv").query(
        "support=='B100' and m==5 and scope=='X2' and base in ['TIFU','historical native']"
    ).set_index(["dataset","level"])
    groups = raw.groupby(["dataset","information_level"])
    stats = groups[["low","upper","width","positive"]].mean()
    count = groups.size()
    rows = []
    levels = []
    for task, title in TASKS.items():
        z = stats.loc[task,"Z0"]
        assert count.loc[task,"Z0"] == saved.at[(task,"Z0"),"count"]
        rows.append([title,f"{count.loc[task,'Z0']:,}",f"{z.low:.2f}",f"{z.upper:.2f}",
                     f"{z.width:.2f}",f"{100*z.positive:.2f}"])
        widths = []
        for level in ("Z0","Z1","Z2","Z3"):
            value = stats.at[(task,level),"width"]
            expected = 100*saved.at[(task,level),"mean"]
            assert abs(value-expected)<1e-10
            widths.append(f"{value:.2f}")
            checks.append((f"{title} {level} mean X2 width",value,expected,
                           str(source.relative_to(ROOT)),"B100, five edits; 100 times hit range / full target size","VERIFIED"))
        levels.append([title,*widths])
        checks.extend(
            (f"{title} Z0 {label}",value,f"{value:.2f}",str(source.relative_to(ROOT)),
            "B100, five edits; arithmetic mean across the evaluated user--task sample","RECOMPUTED")
            for label,value in [("lower endpoint",z.low),("upper endpoint",z.upper),("positive width percent",100*z.positive)]
        )
    table("paper_widths","Six-task Z0 identification at B100 and five edits (X2). Endpoints and widths are macro mean Recall points. The positive column is the percentage of queries with nonzero hit width.",
          "lrrrrr",["Task","Queries","Lower","Upper","Width","Positive (\\%)"],rows)
    table("paper_levels","Mean X2 identification width in Recall points by information level. Z2 uses the archived query-specific disclosure rule.",
          "lrrrr",["Task","Z0","Z1","Z2","Z3"],levels)

    case = V3/"cases/dunnhumby_test_TIFU_fixed_e0_nested_native_.npz"
    with np.load(case) as z:
        normal = 100*z["changes"][:,:,:,1:].mean(axis=-1)/z["targets"][:,None,None]
        support = z["budgets"]
    data = normal.mean(axis=0)
    panel = []
    for d,w,x in zip(support,data[:,0],data[:,2],strict=True):
        label = "Full" if d==0 else f"B{d}"
        panel.append([label,f"{w:.2f}",f"{x:.2f}",f"{x-w:+.2f}"])
        for name,value in [("W",w),("X",x),("X-W",x-w)]:
            checks.append((f"{label} {name} mean capacity",value,f"{value:.2f}",str(case.relative_to(ROOT)),
                           "2,129 TIFU households, equal average of edit caps 1--10, Recall points","RECOMPUTED"))
    table("paper_support","TIFU support path. Every contrast uses exclusive X, within-group W and edit caps 1--10 averaged within household. Units are Recall points.",
          "lrrr",["Candidate support","W","X","X minus W"],panel)
    with (V9/"delivery/07_V9_NUMERICAL_CONSISTENCY_REPORT.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric","recomputed","comparison_or_display","source","protocol","status"])
        writer.writerows(checks)
    print(f"{len(checks)} numerical audit rows")


def figures():
    draw = load(V8/"09_figures_tables/figures.py","v8_frozen_draw")
    draw.MANUSCRIPT = TEX
    draw.drawing()
    draw.archive_figures()
    fig, ax = draw.plt.subplots(figsize=(8.6,1.45))
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    ax.text(.01,.91,"A  From items to correction capacity",fontsize=11,weight="bold")
    positions=(.105,.365,.635,.89)
    labels=(
        "Head and tail\n$P_0$, $C\\setminus P_0$",
        "Group inventories\n$a_i$, $u_j$",
        "Eligible positive pairs\n$f_i$, $n_j$, $A_{ij}$",
        "Hit capacity\n" + r"$\min(m,F_A)$",
    )
    for x,label in zip(positions,labels,strict=True):
        ax.text(x,.42,label,ha="center",va="center",fontsize=10,
                bbox={"boxstyle":"round,pad=.43","fc":"#eff5f8","ec":draw.BLUE})
    for x,y in zip(positions[:-1],positions[1:],strict=True):
        ax.annotate("",(y-.10,.42),(x+.10,.42),
                    arrowprops={"arrowstyle":"->","color":draw.TEAL,"linewidth":1.3})
    draw.save(fig,"variables")


if __name__ == "__main__":
    numbers()
    figures()
