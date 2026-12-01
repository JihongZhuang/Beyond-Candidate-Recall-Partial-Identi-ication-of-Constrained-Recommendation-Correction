"""Build the four-stage structural inference diagram for Figure 2A."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

FIGURES = Path(__file__).resolve().parents[1]/"02_manuscript/figures"
PANELS = [
    ("Evaluation report\nand constraints", [
        "Head and candidate\thit counts","Group inventories","Replacement permissions","Edit budget"]),
    ("Compatible relevance\nconfigurations", [
        "Donor-error vectors","Receiver-relevance vectors","Disclosed group counts"]),
    ("Exact structural\ninference", [
        "Capacitated matching","Sharp endpoints","Joint capacity contrasts"]),
    ("Diagnostic outputs", [
        "Capacity or interval","Endpoint witnesses","Constraint-release effects","Additional information\nrequirements"]),
]


def draw():
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(10.6,2.15))
    fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
    ax.set(xlim=(0,10.6), ylim=(0,2.15))
    ax.axis("off")
    color="#183b50"
    ax.text(.12,2.00,"A   From evaluation reports to structural diagnosis",size=11,weight="bold",color=color)
    for i,(title,items) in enumerate(PANELS):
        x=.12+i*2.61
        ax.add_patch(Rectangle((x,.15),2.42,1.64,edgecolor="#9bb2bf",facecolor="white",lw=1))
        ax.add_patch(Rectangle((x,.00+1.24),2.42,.55,edgecolor="#9bb2bf",facecolor="#e9f1f4",lw=1))
        ax.text(x+.13,1.51,title,va="center",color=color,size=10,weight="bold",linespacing=1.09)
        for row,item in enumerate(items):
            ax.text(x+.13,1.111-.218*row,item.replace("\t"," "),va="top",color="#24323c",size=8.6,linespacing=1.06)
        if i<3:
            ax.annotate("",(x+2.61,.94),(x+2.42,.94),
                        arrowprops={"arrowstyle":"->","color":"#386c78","lw":1.1,"shrinkA":0,"shrinkB":0})
    fig.savefig(FIGURES/"variables.pdf")
    plt.close(fig)


if __name__=="__main__":
    draw()
