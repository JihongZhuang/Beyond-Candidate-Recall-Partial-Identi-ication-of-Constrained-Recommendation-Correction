"""Build ten vector figures with archived values or explicitly illustrative units."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from pathlib import Path

V7 = Path(__file__).resolve().parents[1]
ROOT = V7.parent
MANUSCRIPT = V7 / ("10_manuscript" if (V7/"10_manuscript").is_dir() else "manuscript")
V4 = "STRUCTURAL_IDENTIFIABILITY_V4"
HIST = V4 + "/09_historical_experiments/"
V3 = "STORE-MIND-FINAL-V3/results/v3/"
ACTUAL = "STORE-MIND-FINAL-V4/results/realization_gap_results.csv"


def read(path):
    return pd.read_csv(ROOT / path)


def panels():
    primary = read(HIST+"bounds_summary.csv").query(
        "support=='B100' and m==5 and (base=='TIFU' or base=='historical native')"
    )
    cells = pd.read_parquet(ROOT/HIST/"per_query_bounds.parquet").query(
        "support=='B100' and edit_budget==5 and information_level=='Z0' and scope=='X2' "
        "and (base=='TIFU' or base=='historical native')"
    ).copy()
    for label, col in [("Min","lower_bound"),("Max","upper_bound"),("Seen","observed_capacity")]:
        cells[label] = 100*cells[col]/cells.targets
    ranges = cells.groupby("dataset")[["Min","Max","Seen"]].mean()
    order = ["dunnhumby","MovieLens-1M","Retailrocket_view","FoodAPS","Last.fm","Online Retail II"]
    intervals = primary.query("level=='Z0' and scope=='X2'").set_index("dataset").join(ranges).loc[order].copy()
    intervals["Task"] = ["Grocery","MovieLens-1M","Retailrocket","FoodAPS","Last.fm","Online Retail II"]
    intervals["Width"] = 100*intervals["mean"]
    scope = "dataset=='dunnhumby' and split=='test' and model=='TIFU' and scope=='nested_native'"
    frontier = read(V3+"reversal_frontiers.csv").query(scope)
    contrasts = read(V3+"main_results.csv").query(scope)
    controls = read("research_upgrade/experiments/permission_control_summary.csv").query(
        "grouping=='Department minus repeat/explore'"
    )
    regrets = read(HIST+"b100_observed_regret.csv")
    return primary, intervals, frontier, contrasts, controls, regrets

BLUE, TEAL, ORANGE, INK, GRAY = "#285384", "#007c79", "#ac5025", "#1c2832", "#5b6875"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
                     "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRAY, "pdf.fonttype": 42, "axes.grid": False})


def save(fig, name):
    fig.savefig(MANUSCRIPT / "figures" / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08,
                metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def simple(width=7.4, height=2.5):
    return plt.subplots(figsize=(width, height), layout="constrained")


def drawing():
    fig, ax = simple(8.9, 2.35)
    ax.set(xlim=(0, 10), ylim=(0, 2.6))
    ax.axis("off")
    for i, colors in enumerate(((TEAL, GRAY), (GRAY, TEAL))):
        x = 5*i
        ax.text(x+.22, 2.43, f"Configuration {'AB'[i]}", weight="bold")
        ax.text(x+1.27, 1.94, "Displayed list", ha="center")
        ax.text(x+3.50, 1.94, "Candidate tail", ha="center")
        labels = ["A · Repeat", "B · Repeat", "C · Repeat", "D · Explore"]
        for dx, label, color in zip([.69, 1.86, 2.9, 4.1], labels, [TEAL, GRAY, *colors]):
            tag = "Relevant" if color == TEAL else "Irrelevant"
            ax.text(x+dx, 1.23, f"{label}\n{tag}", color="white", size=8.6, ha="center", va="center",
                    bbox={"boxstyle":"round,pad=.34", "facecolor":color, "edgecolor":"none"})
        ax.plot([x+2.38]*2, [.88, 1.72], color="#ccd8df", lw=.9)
        ax.text(x+.24, .38, "W = 1 hit, X = 0 hits" if not i else "W = 0 hits, X = 1 hit",
                weight="bold", color=INK)
    ax.plot([4.85,4.85],[.30,2.48],color="#ccd8df",lw=1)
    save(fig, "equal")

    fig, ax = simple(8.4, 2.0)
    ax.set(xlim=(-.55, 12.7), ylim=(-.3, 2.55))
    ax.axis("off")
    for x, y, label in [(0, 1.06, "Source"), (3, 1.74, "R"), (3, .32, "E"),
                        (7, 1.74, "R"), (7, .32, "E"), (9.6, 1.06, "Sink"),
                        (12.1, 1.06, "End")]:
        ax.text(x, y, label, ha="center", va="center", color="white",
                bbox={"boxstyle": "round,pad=.34", "facecolor": BLUE if x in (0, 9.6, 12.1) else TEAL,
                      "edgecolor": "none"}, zorder=5)
    for x, y, xx, yy, label in [
        (.42, 1.06, 2.77, 1.74, r"$f_R$"), (.42, 1.06, 2.77, .32, r"$f_E$"),
        (3.25, 1.74, 6.75, 1.74, ""), (3.25, .32, 6.75, .32, ""), (3.25, 1.74, 6.75, .32, ""),
        (7.24, 1.74, 9.17, 1.06, r"$n_R$"), (7.24, .32, 9.17, 1.06, r"$n_E$"),
        (10.03, 1.06, 11.69, 1.06, r"$m$")]:
        ax.annotate("", (xx, yy), (x, y), arrowprops={"arrowstyle": "->", "color": GRAY})
        if label:
            ax.text((x+xx)/2, (y+yy)/2+.16, label, ha="center")
    ax.text(3, 2.25, "Errors in initial list", ha="center")
    ax.text(7, 2.25, "Relevant tail", ha="center")
    ax.text(5, -.06, "Allowed replacements", ha="center")
    ax.plot([1.18, 1.18, 8.05, 8.05], [2.06, .82, .82, -.01], ls="--", lw=1.3, color=ORANGE, zorder=2)
    ax.text(8.3, .0, "Example cut", color=ORANGE, va="center")
    ax.text(10.85, 1.64, "Edit cap", ha="center")
    save(fig, "flow")

    fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.5), sharey=True, layout="constrained")
    nr, ne = np.meshgrid(np.arange(13), np.arange(13))
    within = np.minimum(5, np.minimum(8, nr) + np.minimum(2, ne))
    cross = np.minimum(5, np.maximum(np.minimum(8, ne), np.minimum(2, nr)))
    for axis, values, title, color_map in zip(
        axes, [within, cross, cross - within], ["Within W", "Exclusive cross X", "X minus W"],
        ["Blues", "GnBu", "RdBu_r"],
    ):
        normalization = TwoSlopeNorm(vmin=-5, vcenter=0, vmax=5) if title == "X minus W" else None
        if normalization:
            plot = axis.imshow(values, origin="lower", cmap=color_map, norm=normalization)
        else:
            plot = axis.imshow(values, origin="lower", cmap=color_map, vmin=0, vmax=5)
            axis.contour(values, levels=[4.5], colors=[INK], linestyles=":", linewidths=1.25)
        axis.set(title=title, xticks=[0, 4, 8, 12], yticks=[0, 4, 8, 12])
        fig.colorbar(plot, ax=axis, shrink=.82, ticks=[-5, 0, 5] if normalization else [0, 5], label="Hits")
    axes[0].set_ylabel("Relevant explore candidates")
    fig.supxlabel("Relevant repeat candidates", fontsize=10.5)
    save(fig, "phase")


def archive_figures():
    primary, intervals, frontier, contrasts, controls, regrets = panels()
    fig, (ax, diff) = plt.subplots(1, 2, figsize=(9.8, 2.25), layout="constrained")
    path = frontier.query("m == -1").copy()
    ticks = np.arange(len(path))
    for key, color, marker in [("W", BLUE, "o"), ("X", TEAL, "s")]:
        ax.plot(ticks, 100*path[key], color=color, marker=marker, ms=3.5, label=key)
    ax.legend(frameon=False)
    diff.plot(ticks, 100*path.D, color=TEAL, marker="s", ms=3.5)
    diff.axhline(0, color=GRAY, lw=.8)
    diff.set_title("B100 −12.70 pp  ·  Full +16.06 pp  ·  Shift +28.76 pp", fontsize=8.9)
    for ix, b in enumerate(path.budget):
        row = contrasts.loc[contrasts.contrast == f"D_{b}"]
        if len(row):
            r = row.iloc[0]
            diff.vlines(ix, 100*r.lo, 100*r.hi, color=BLUE, lw=3, alpha=.75)
    for a, y in [(ax, "Capacity (Recall points)"), (diff, "X minus W (Recall points)")]:
        a.set_xticks(ticks, [str(i) if i else "Full" for i in path.budget], rotation=34)
        a.set(xlabel="Candidate support", ylabel=y)
    save(fig, "support")

    fig, (ax, ci) = plt.subplots(1, 2, figsize=(9, 2.35), layout="constrained")
    ix = np.arange(len(intervals))
    ax.hlines(ix, intervals.Min, intervals.Max, color=BLUE, lw=2.4)
    ax.scatter(intervals.Seen, ix, color=TEAL, s=23, zorder=3)
    ax.set_yticks(ix, intervals.Task)
    ax.invert_yaxis()
    ax.set_xlabel("Observed and sharp endpoints (pp)")
    ci.hlines(ix, 100*intervals.lo.astype(float), 100*intervals.hi.astype(float), color=ORANGE, lw=2)
    ci.scatter(intervals.Width, ix, color=ORANGE, marker="s", s=12)
    ci.set(yticks=ix, yticklabels=[], ylim=ax.get_ylim(), xlabel="Mean width and sampling CI (pp)")
    save(fig, "intervals")

    fig, ax = simple(7.5, 2.3)
    x2 = primary.query("scope == 'X2'").pivot(index="level", columns="dataset", values="mean")
    for name, style, color in [("dunnhumby", "o", TEAL), ("MovieLens-1M", "s", BLUE),
                               ("Online Retail II", "^", ORANGE), ("Last.fm", "D", GRAY),
                               ("FoodAPS", "*", "#563f70"), ("Retailrocket_view", "+", INK)]:
        label = {"dunnhumby": "Grocery", "Retailrocket_view": "Retailrocket"}.get(name, name)
        ax.plot(x2.index, 100*x2[name], marker=style, ms=5, label=label, color=color, lw=1.4)
    ax.set(xlabel="Disclosed information (Z2 adds a relevant tail count)", ylabel="Mean width (Recall points)")
    ax.legend(frameon=False, ncols=2, loc="upper right")
    save(fig, "levels")

    fig, (ax, res) = plt.subplots(1, 2, figsize=(8.8, 2.1), layout="constrained",
                                  gridspec_kw={"width_ratios": [1.4, 1]})
    ix = np.arange(len(controls))
    ax.axvline(100*controls.original.iloc[0], color=BLUE, lw=1, ls="--", label="Natural contrast")
    ax.scatter(100*controls.random, ix, color=TEAL)
    ax.set_yticks(ix, controls.control)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_xlabel("Control contrast (pp)")
    res.axvline(0, color=GRAY, lw=.8)
    res.hlines(ix, 100*controls.lo, 100*controls.hi, color=ORANGE, lw=2)
    res.scatter(100*controls.difference, ix, color=ORANGE, s=15)
    res.set(yticks=ix, yticklabels=[], ylim=ax.get_ylim(), xlabel="Natural minus control (pp)")
    save(fig, "permissions")

    fig, ax = simple(6.1, 2.0)
    r = regrets.loc[regrets.selector.isin(["Joint deterministic", "Joint randomized"]),
                    ["worst", "mean", "lo", "hi"]].astype(float)
    ix = np.arange(len(r))
    ax.bar(ix-.17, 100*r.worst, width=.33, color=BLUE, label="Worst-case guarantee")
    ax.bar(ix+.17, 100*r["mean"], width=.33, color=TEAL, label="Observed")
    ax.vlines(ix+.17, 100*r.lo, 100*r.hi, color=INK, lw=1.4)
    ax.set_xticks(ix, ["Deterministic", "Randomized"])
    ax.set(ylim=(0, 5.2), ylabel="Capacity regret (pp)")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "regret")

    diagnostic_case(intervals)

    fig, ax = simple(6.8, 2.1)
    gains = read(ACTUAL).query("section == 'gains' and budget == 0 and strategy in ['W','X']")
    data = 100*gains.pivot(index="strategy", columns="metric", values="estimate").loc[["W", "X"]]
    actual = data.real.to_numpy()
    gap = data.same_edits_gap.to_numpy()
    unused = data.unused_opportunity.to_numpy()
    labels = ["W", "X"]
    ax.barh(labels, gap, left=actual, height=.40, color=TEAL, label="Gap at executed count")
    ax.barh(labels, unused, left=actual+gap, height=.40, color=BLUE, label="Unused capacity")
    ax.scatter(actual, labels, marker="D", color=ORANGE, s=32, zorder=4, label="Realized gain")
    for family, value in zip(labels, data.oracle):
        ax.text(value + .18, family, f"{value:.2f}", va="center", size=9)
    ax.set_yticks([0,1], ["W\nActual −0.02", "X\nActual +0.09"])
    ax.set(xlabel="Gain in Recall points", xlim=(-1.5, 20.6), xticks=[-1, 0, 5, 10, 15, 20])
    ax.legend(frameon=False, ncols=3, fontsize=8.3, loc="lower center", bbox_to_anchor=(.5, 1.0))
    save(fig, "realization")


def diagnostic_case(intervals):
    rows = read("STRUCTURAL_IDENTIFIABILITY_V4/07_diagnostic_protocol/per_query.csv")
    summary = read("STRUCTURAL_IDENTIFIABILITY_V4/07_diagnostic_protocol/summary.csv").set_index("metric")
    case = intervals.loc["dunnhumby"]
    point = lambda key: 100*(rows[key]/rows.targets).mean()
    metric = lambda key: 100*summary.at[key,"mean"]
    actual = point("G")
    capacity = point("r")
    assert abs(capacity-case.Seen)<1e-12
    np.testing.assert_allclose(rows.retrieval+rows.permissions+rows.budget,
                               rows.avg_R+rows.avg_A+rows.avg_M,atol=1e-12,rtol=0)
    fig = plt.figure(figsize=(9.3,5.05),layout="constrained")
    grids = fig.add_gridspec(3,2,height_ratios=[1,1.05,.82])
    a=fig.add_subplot(grids[0,0])
    b=fig.add_subplot(grids[0,1])
    c=fig.add_subplot(grids[1,0])
    d=fig.add_subplot(grids[1,1])
    e=fig.add_subplot(grids[2,:])
    for ax,title in zip((a,b,c,d,e),("A  Conventional evaluation","B  Identification from Z0",
                "C  Separate releases at B100","D  Attribution of total headroom","E  Capacity and realized gain")):
        ax.set_title(title,loc="left",weight="bold",fontsize=10.6,pad=5)
    conv=100*rows[["initial_recall","candidate_recall"]].mean().to_numpy()
    a.barh([0,1],conv,color=[BLUE,TEAL],height=.39)
    a.set_yticks([0,1],["Initial Recall","Candidate recall"])
    a.set(xlim=(0,40),xlabel="Percent")
    a.invert_yaxis()
    for i,x in enumerate(conv):
        a.text(x+.55,i,f"{x:.2f}",va="center",fontsize=9)

    b.hlines(0,case.Min,case.Max,color=BLUE,lw=2.4)
    b.scatter([case.Min,case.Max],[0,0],color=BLUE,marker="|",s=100)
    b.scatter([case.Seen],[0],color=TEAL,marker="D",s=40,zorder=4)
    for x,label,y in [(case.Min,f"{case.Min:.2f}",.14),(case.Max,f"{case.Max:.2f}",.14),
                      (case.Seen,f"Observed {case.Seen:.2f}",-.23)]:
        b.text(x,y,label,ha="center",va="center",fontsize=8.8)
    b.set(xlim=(-.3,5),ylim=(-.38,.28),yticks=[],xlabel="Capacity (Recall points)")
    b.spines["left"].set_visible(False)

    releases=[metric(key) for key in ("release_R","release_A","release_M")]
    labels=["Support","Permissions","Edit cap"]
    c.barh(range(3),releases,color=[BLUE,TEAL,ORANGE],height=.42)
    c.set_yticks(range(3),labels)
    c.set(xlim=(0,46),xlabel="Added capacity (Recall points)")
    c.invert_yaxis()
    for i,x in enumerate(releases):
        c.text(x+.55,i,f"{x:.2f}" if i!=2 else f"{x:.4f}",va="center",fontsize=8.5)

    groups=[["retrieval","permissions","budget","realization"],["avg_R","avg_A","avg_M","realization"]]
    left=np.zeros(2)
    for i,(label,color) in enumerate(zip(["Support","Permissions","Budget","Realization"],[BLUE,TEAL,ORANGE,GRAY])):
        val=np.array([metric(g[i]) for g in groups])
        d.barh([0,1],val,left=left,color=color,height=.42,label=label)
        left+=val
    d.set_yticks([0,1],["Ordered","Six orders"])
    d.set(xlim=(0,63),xlabel="Headroom (Recall points)")
    d.invert_yaxis()
    d.legend(frameon=False,ncols=4,fontsize=7.4,loc="center left",bbox_to_anchor=(0,.50),
             columnspacing=.72,handletextpad=.35)

    e.axvline(0,color="#b0b8c1",lw=.8)
    e.hlines(0,actual,capacity,color="#7791a3",lw=2)
    e.scatter([actual,capacity],[0,0],marker="D",color=[ORANGE,TEAL],s=42,zorder=4)
    e.text(actual,-.19,f"Realized {actual:+.4f}",ha="center",va="center",fontsize=8.8)
    e.text(capacity,.14,f"Capacity {capacity:.2f}",ha="center",va="center",fontsize=8.8)
    e.text((actual+capacity)/2,.14,f"Gap {point('realization'):.4f}",ha="center",va="center",fontsize=8.8)
    e.set(xlim=(-.18,.93),ylim=(-.30,.28),yticks=[],xticks=[-.1,0,.2,.4,.6,.8],
          xlabel="Gain (Recall points)")
    e.spines["left"].set_visible(False)
    save(fig,"diagnostics")


if __name__ == "__main__":
    drawing()
    archive_figures()
