"""Replay V10 claims using frozen sources from the prior workspace."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

V10 = Path(__file__).resolve().parents[1]
ROOT = V10.parent
OUT = V10 / "06_verified_results"
HIST = ROOT / "STRUCTURAL_IDENTIFIABILITY_V4/09_historical_experiments"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def matched_and_models(evidence):
    raw = pd.read_parquet(HIST / "per_query_bounds.parquet", filters=[
        ("dataset", "==", "dunnhumby"), ("edit_budget", "==", 5)
    ])
    cells = ["a", "f", "u", "n"]
    z3 = raw.query("base == 'TIFU' and support == 'B500' and information_level == 'Z3'")
    q = z3.pivot(index=["user", "targets", *cells], columns="scope", values="observed_capacity").reset_index()
    vectors = {k: q[k].str.split(",").map(lambda x: tuple(map(int, x))) for k in cells}
    q["h"] = vectors["a"].map(sum) - vectors["f"].map(sum)
    q["c"] = q.h + vectors["n"].map(sum)
    report = ["targets", "h", "c", "a", "u", "f"]
    repeats = [g for _, g in q.groupby(report) if len(g) > 1]
    assert len(repeats) == 68 and sum(map(len, repeats)) == 163
    diverse = [g for g in repeats if g.X2.nunique() > 1]
    assert len(diverse) == 2
    for g in diverse:
        assert len(g) == 2 and ((g.X - g.W) > 0).sum() == ((g.X - g.W) < 0).sum() == 1
        assert g.X2.max() - g.X2.min() == 1
    full = [g for _, g in q.groupby([*report, "n"]) if len(g) > 1]
    assert len(full) == 66 and all(g.X2.nunique() == 1 for g in full)
    sort = diverse[0].sort_values(["W", "X"], ascending=[False, True])
    def vec(raw_vector):
        return "(" + ",".join(reversed(raw_vector.split(","))) + ")"
    rows = []
    for title, r in zip(("A", "B"),sort.itertuples(), strict=True):
        rows.append([title, r.targets, r.h, r.c, *(vec(getattr(r,k)) for k in ("a","u","f","n")), int(r.W), int(r.X), int(r.X2)])
    pd.DataFrame(rows, columns="case y h c a u f n W X X2".split()).to_csv(OUT/"MATCHED_Z1_CERTIFICATE.csv", index=False)
    evidence.table("matched_z1", "One archived matched Z1 stratum at B500 and five edits. Vectors use repeat--explore order; capacities are in hits. The receiver vector is withheld in Z1.", "lrrrllllrrr",
                   "Case $y$ $h$ $c$ $a$ $u$ $f$ $n$ W X X2".split(),
                   [[*r[:4], *["$"+x+"$" for x in r[4:8]], *r[8:]] for r in rows])

    models = raw.query("support == 'B100' and scope == 'X2' and information_level == 'Z0'").copy()
    models["h"] = models.a.str.split(",").map(lambda x: sum(map(int,x))) - models.f.str.split(",").map(lambda x: sum(map(int,x)))
    models["c"] = models.h + models.n.str.split(",").map(lambda x: sum(map(int,x)))
    models["width"] = models.upper_bound - models.lower_bound
    values = models[["h","c","observed_capacity","width"]].div(models.targets,axis=0).mul(100)
    result = values.groupby(models.base).mean()
    assert models.groupby("base").size().eq(2129).all()
    reference = pd.read_csv(ROOT/"research_upgrade/experiments/multi_initial_summary.csv")
    reference = reference.query("K==10 and m==5 and support=='B100' and mode=='X2'").set_index("base")
    existing = result.index.intersection(reference.index)
    np.testing.assert_allclose(result.loc[existing].iloc[:,:3],100*reference.loc[existing,["initial_recall","coverage","capacity"]],atol=1e-8)
    result.to_csv(OUT/"SEVEN_HEAD_REPLAY.csv",index_label="Head")
    evidence.table("robustness", "Seven archived initial lists on the same 2,129 grocery households; B100, five edits, X2 and Z0. Initial and candidate Recall are percentages; capacity and width are Recall points.", "lrrrr",
                   ["Initial list","Initial Recall","Candidate recall","Capacity","Width"],
                   [[k,*[f"{v:.2f}" for v in r]] for k,r in result.iterrows()])


def bootstrap():
    audit = load(ROOT/"V8_FINAL_JOURNAL/v8_audit/recompute.py", "v8support")
    audit.support()
    rows = []
    for metric, value, compare, source, contract, verdict in audit.CHECKS:
        if metric.startswith(("Budget average ", "Five edits ")):
            rows.append([metric,value,compare,2129,4000,3401 if metric.startswith("Budget average") else 3411,
                         "95% percentile",source,"changes,budgets,targets",contract,verdict])
    pd.DataFrame(rows,columns=["Metric","Recomputed","Published_Rounding","Households","Draws","Seed","CI","Source","Fields","Protocol","Status"]).to_csv(
        V10/"14_delivery/12_V10_BOOTSTRAP_INTERVAL_AUDIT.csv",index=False)


def flow(evidence):
    draw = evidence.load(ROOT/"V8_FINAL_JOURNAL/09_figures_tables/figures.py","v8draw_v10")
    fig, ax = draw.plt.subplots(figsize=(8.6,3.0))
    ax.set(xlim=(-.2,10.2),ylim=(-.65,2.8))
    ax.axis("off")
    nodes = {"Source":(.4,1),"Donor R":(3,2),"Donor E":(3,0),"Receiver R":(7,2),"Receiver E":(7,0),"Sink":(9.6,1)}
    left = {"Source","Donor E","Receiver E"}
    for name, (x,y) in nodes.items():
        ax.text(x,y,name,ha="center",va="center",fontsize=10,zorder=4,bbox={
            "boxstyle":"round,pad=.44","fc":"#e3f2f8" if name in left else "#fff2de","ec":"#23455b"})
    arcs = [("Source","Donor R","4 / 4",(.7,.22)),("Source","Donor E","2 / 5",(.7,-.30)),
            ("Donor R","Receiver R","4",(.0,.18)),("Donor E","Receiver E","2",(.0,-.25)),
            ("Receiver R","Sink","4 / 7",(-.75,.22)),("Receiver E","Sink","2 / 2",(-.75,-.30))]
    for a,b,label,(dx,dy) in arcs:
        x,y=nodes[a]; u,v=nodes[b]
        ax.annotate("",(u,v),(x,y),arrowprops={"arrowstyle":"-|>","shrinkA":29,"shrinkB":33,"color":"#233e52","lw":1.35})
        ax.text((x+u)/2+dx,(y+v)/2+dy,label,ha="center",fontsize=10)
    ax.plot([1.4,1.4,8.65,8.65],[2.55,1.02,1.02,-.42],ls="--",lw=1.4,color="#aa5534",zorder=1)
    ax.text(4.9,1.15,"cut capacity = 4 + 2",ha="center",color="#96462a",fontsize=10)
    ax.text(.15,2.6,"B   Within-group certificate",weight="bold",fontsize=11)
    ax.text(9.95,2.6,"Total flow = 6 hits; edit cap = 8",ha="right",fontsize=10)
    ax.text(.15,-.49,"Numbers on outer arcs are flow / capacity. Internal arcs permit only R to R and E to E.",fontsize=9)
    draw.MANUSCRIPT=evidence.TEX
    draw.save(fig,"flow")


def run():
    old = ROOT/"V9_FINAL_JOURNAL_MASTER"
    evidence = load(old/"audit/generate_evidence.py", "v9_evidence_v10")
    evidence.TEX = V10/"02_manuscript"
    build = V10/"13_final_audit/build"
    build.mkdir(parents=True,exist_ok=True)
    evidence.V9 = build
    (build/"delivery").mkdir(exist_ok=True)
    evidence.numbers()
    (OUT/"NUMBER_CHECKS.csv").write_bytes((build/"delivery/07_V9_NUMERICAL_CONSISTENCY_REPORT.csv").read_bytes())
    matched_and_models(evidence)
    bootstrap()
    evidence.figures()
    flow(evidence)


if __name__ == "__main__":
    run()
