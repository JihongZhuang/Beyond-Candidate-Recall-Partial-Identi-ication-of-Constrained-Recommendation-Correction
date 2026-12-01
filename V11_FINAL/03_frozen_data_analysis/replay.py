"""Recompute V11 tables, counts and interval provenance from frozen inputs."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

V11 = Path(__file__).resolve().parents[1]
ROOT = V11.parent
OUT = V11/"03_frozen_data_analysis"
TEX = V11/"07_manuscript"
BOUNDS = "STRUCTURAL_IDENTIFIABILITY_V4/09_historical_experiments/per_query_bounds.parquet"
CASE = "STORE-MIND-FINAL-V3/results/v3/cases/dunnhumby_test_TIFU_fixed_e0_nested_native_"
HARM = "STORE-MIND-FINAL-REVISION/results/harmonized_query_capacities.parquet"
TASKS = {"dunnhumby":"Complete Journey","MovieLens-1M":"MovieLens-1M","Retailrocket_view":"Retailrocket",
         "FoodAPS":"FoodAPS","Last.fm":"Last.fm","Online Retail II":"Online Retail II"}


def module(relative,name):
    spec=importlib.util.spec_from_file_location(name,ROOT/relative)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def vectors(q,column):
    return np.array([list(map(int,x.split(","))) for x in q[column]])


def bootstrap(values,seed,draws,confidence=.95):
    rng=np.random.default_rng(seed)
    x=np.asarray(values)
    dist=np.concatenate([x[rng.integers(len(x),size=(100,len(x)))].mean(axis=1) for _ in range(draws//100)])
    return np.quantile(dist,[(1-confidence)/2,(1+confidence)/2])


def key_hash(ids):
    return sha256("\n".join(sorted(map(str,ids))).encode()).hexdigest()


def ceilings_and_retail(table):
    q=pd.read_parquet(ROOT/BOUNDS,filters=[("support","==","B100"),("edit_budget","==",5),
                      ("scope","==","X2"),("information_level","==","Z0")])
    q=q[q.base.isin(["historical native","TIFU"])].copy()
    assert len(q)==10906 and not q.duplicated(["dataset","user"]).any()
    width_data=[]
    rows=[]
    for dataset,name in TASKS.items():
        d=q[q.dataset==dataset]
        K,D,N=vectors(d,"a").sum(1),vectors(d,"f").sum(1),vectors(d,"n").sum(1)
        h,c=K-D,K-D+N
        y=d.targets.to_numpy()
        np.testing.assert_allclose(h/y,d.initial_recall,atol=1e-12)
        np.testing.assert_allclose(c/y,d.candidate_recall,atol=1e-12)
        B=np.minimum(5,np.minimum(D,N))
        low,hi,seen=[d[k].to_numpy() for k in ("lower_bound","upper_bound","observed_capacity")]
        assert ((0<=low)&(low<=seen)&(seen<=hi)&(hi<=B)&(c<=y)).all()
        mean=lambda values: float(np.mean(100*values/y))
        rows.append((name,len(d),mean(B),mean(hi),mean(B-hi),100*np.mean(B>hi),mean(seen),
                     mean(B-seen),100*np.mean(B>seen),100*mean(B-hi)/mean(B) if mean(B)>0 else None))
        wid=100*(hi-low)/y
        width_data.append((name,len(d),mean(low),mean(hi),mean(seen),float(wid.mean()),
                           *bootstrap(wid,764329,10000),key_hash(d.user)))
    summary=pd.DataFrame(rows,columns="dataset queries unrestricted sharp_upper tightening positive_tightening_percent observed overestimate positive_overestimate_percent relative_mean_percent".split())
    summary.to_csv(OUT/"SIX_TASK_CEILING.csv",index=False)
    pd.DataFrame(width_data,columns="dataset queries mean_lower mean_upper mean_observed mean_width ci_low ci_high query_set_sha256".split()).to_csv(OUT/"WIDTHS_AND_CI.csv",index=False)
    table("ceiling-comparison","Structural tightening of unrestricted correction ceilings across recommendation tasks. The support is B100, with X2, five edits and Z0. Capacity columns are macro mean Recall percentage points; Positive is the percentage with strictly positive tightening.",
          "lrrrrrr",["Task","Queries","Ceiling","Sharp upper","Tightening","Positive","Observed"],
          [[r[0],f"{r[1]:,}",*[f"{v:.2f}" for v in r[2:7]]] for r in rows])

    d=q[q.dataset=="Retailrocket_view"]
    a,u,f,n=[vectors(d,col) for col in ("a","u","f","n")]
    h=a.sum(1)-f.sum(1)
    c=h+n.sum(1)
    assert len(d)==6606 and d.targets.eq(1).all() and a.shape[1]==3
    assert ((h==0)|(h==1)).all() and ((c==0)|(c==1)).all()
    tail=(h==0)&(c==1)
    assert (f[tail]==a[tail]).all()
    possible=u>0
    off_diagonal=1-np.eye(3,dtype=int)
    reach=(a@off_diagonal)>0
    assert possible[tail].any(axis=1).all()
    low=tail&(reach|~possible).all(axis=1)
    high=tail&(reach&possible).any(axis=1)
    assert np.array_equal(low,d.lower_bound) and np.array_equal(high,d.upper_bound)
    seen=tail&(reach&(n>0)).any(axis=1)
    assert np.array_equal(seen,d.observed_capacity)
    classes=[("Initial hit",h==1),("Candidate miss",c==0),("Tail hit",tail),
             ("Tail hit, all possible bins reachable",low),
             ("Tail hit, all possible bins unreachable",tail&~high),
             ("Tail hit, mixed reachability",high&~low)]
    struct=[(key,int(mask.sum()),100*mask.mean()) for key,mask in classes]
    pd.DataFrame(struct,columns=["case","queries","percent_of_all"]).to_csv(OUT/"RETAILROCKET_STRUCTURE.csv",index=False)
    assert sum(x[1] for x in struct[:3])==len(d) and sum(x[1] for x in struct[3:])==int(tail.sum())
    table("retailrocket-structure","Retailrocket single-target reports by reachability under X2. Tail-hit subrows partition the tail-hit row. Percentages use all 6,606 queries.",
          "lrr",["Case","Queries","Share (\\%)"],[(k,f"{n:,}",f"{p:.2f}") for k,n,p in struct])
    return summary,struct,width_data


def matched_report():
    data = pd.read_csv(OUT/"MATCHED_Z1_CERTIFICATE.csv")
    assert len(data)==2 and data[["y","h","c","a","u","f"]].nunique().eq(1).all()
    row=data.iloc[0]
    decode = lambda text: tuple(map(int,text.strip("()").split(",")))
    a,u,f = (decode(row[k]) for k in ("a","u","f"))
    assert sum(a)==10 and row.y==3 and row.h==0 and row.c==1
    total=int(row.c-row.h)
    configurations=[(n,total-n) for n in range(total+1) if n<=u[0] and total-n<=u[1]]
    cases=[]
    for n in configurations:
        w=min(5,min(f[0],n[0])+min(f[1],n[1]))
        first,second=min(f[0],n[1]),min(f[1],n[0])
        vals=w,min(5,max(first,second)),min(5,first+second)
        seen=data.loc[data.n.map(decode).map(lambda x:x==n),["W","X","X2"]]
        assert len(seen)==1 and tuple(seen.iloc[0])==vals
        cases.append((*vals,vals[1]-vals[0]))
    assert [sorted(set(x)) for x in zip(*cases)]==[[0,1],[0,1],[0,1],[-1,1]]
    result = dict(head_size=sum(a),target_size=int(row.y),budget=5,a=a,u=u,f=f,
                  receiver_allocations=configurations,W=[0,1],X=[0,1],X2=[0,1],joint_attainable=[-1,1])
    (OUT/"MATCHED_REPORT_IDENTIFICATION.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


def support_and_bootstrap(width_data):
    with np.load(ROOT/(CASE+".npz")) as z:
        limits=z["budgets"].tolist()
        ids=z["users"]
        changes=z["changes"].astype(int)
        targets=z["targets"]
    parquet=pd.read_parquet(ROOT/(CASE+".parquet"))
    assert len(parquet)==len(ids)*len(limits)
    def data(col):
        return parquet.pivot(index="user",columns="budget",values=col).loc[ids,limits].to_numpy()
    fr,fe,nr,ne=[data(col) for col in ("fp_r","fp_e","fn_r","fn_e")]
    assert (fr==fr[:,[0]]).all() and (fe==fe[:,[0]]).all()
    m=np.arange(1,11)
    within=np.minimum((np.minimum(fr,nr)+np.minimum(fe,ne))[:,:,None],m)
    cross=np.minimum(np.maximum(np.minimum(fr,ne),np.minimum(fe,nr))[:,:,None],m)
    threshold=np.where(fr>fe,nr+fe,ne+fr)
    active=np.where(fr>fe,ne,nr)
    margin=np.minimum(np.minimum(np.maximum(fr,fe),active)[:,:,None],m)-threshold[:,:,None]
    gate=(fr!=fe)[:,:,None]&(margin>0)
    assert np.array_equal(gate,cross>within)
    assert np.array_equal(within,changes[:,:,0,1:]) and np.array_equal(cross,changes[:,:,2,1:])
    diff=cross-within
    sign=np.sign(diff.sum(axis=2))
    b,full=limits.index(100),limits.index(0)
    path=(np.maximum.accumulate(sign<0,axis=1)&(sign>0)).any(axis=1)
    ends=(sign[:,b]<0)&(sign[:,full]>0)
    assert (int(path.sum()),int(ends.sum()))==(534,433)
    fixed=(sign[:,b]<0)&(sign[:,full]>0)
    result=dict(households=len(ids), depths=limits, fixed_budget_comparisons=int(gate.size),
                comparisons_in_433_endpoint_stratum=int(gate[fixed].size), comparisons_disagree=0,
                path_switches=int(path.sum()), endpoint_switches=int(ends.sum()),
                fixed_five_W_to_X=int(((diff[:,b,4]<0)&(diff[:,full,4]>0)).sum()))
    (OUT/"SUPPORT_MECHANISM.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    ids_hash=key_hash(ids)
    out=[]
    def add(cid,source,query_hash,unit,seed,draws,cl,adj,agg,expected,computed,why,status):
        out.append((cid,source,"03_frozen_data_analysis/BOOTSTRAP_REPLAY.csv",query_hash,
                    "macro Recall percentage points",agg,seed,unit,draws,cl,"percentile",
                    adj,*expected,*computed,why,status))
    for name,n,*more in width_data:
        lo,hi,hashed=more[-3:]
        add("Width: "+name,BOUNDS,hashed,"user",764329,10000,"95%","nominal",
            "macro mean normalized sharp width",(lo,hi),(lo,hi),"Historical bounds summary checked by V8 replay below","REPRODUCED")
    for label,a,seed,expected in [("Budget-averaged",diff.mean(axis=2),3401,(27.27,30.22)),
                                  ("Fixed-five",diff[:,:,4],3411,(28.96,32.09))]:
        vals=100*(a[:,full]-a[:,b])/targets
        ci=bootstrap(vals,seed,4000)
        assert tuple(np.round(ci,2))==expected
        add(label,CASE+".npz",ids_hash,"paired household",seed,4000,"95%","nominal CI; Holm for registered secondary tests",
            "full minus B100, X minus W",expected,ci,"Published interval reproduced to reporting precision","REPRODUCED")
    add("Fixed-five, alternate V7 printed values",
        "V7_FINAL_JOURNAL/10_manuscript/sections/results.tex","unverified for alternative",
        "unverified","unverified","unverified","unverified","unverified",
        "printed +30.54-point fixed-five contrast",(29.01,32.12),
        bootstrap(100*(diff[:,full,4]-diff[:,b,4])/targets,3411,4000),
        "No matching seed, draws, confidence level, query set, statistic implementation or adjustment recovered for the older interval",
        "ORIGINAL_PROVENANCE_UNRESOLVED")
    external="STORE-MIND-FINAL-JOURNAL/results/"
    last=pd.read_parquet(ROOT/(external+"lastfm_replay/lastfm_queries.parquet")).query("split=='test'")
    cart=pd.read_csv(ROOT/(external+"online_retail_query_results.csv")).query("split=='test'")
    food=pd.read_parquet(ROOT/HARM).query("task=='FoodAPS' and m==5 and scope in ['X','W']")
    paired=[
        ("Last.fm",external+"lastfm_replay/lastfm_queries.parquet",last.assign(d=last.X2-last.W).pivot(index="user",columns="budget",values="d"),.975,
         "Bonferroni for two primary endpoints",(10.62,6.05,15.45)),
        ("Online Retail II",external+"online_retail_query_results.csv",cart.assign(d=cart.O_X-cart.O_W).pivot(index="user",columns="support",values="d"),.99,
         "five locked 99% intervals",(13.49,11.12,15.86)),
        ("FoodAPS",HARM,food.pivot(index="user",columns=["scope","support"],values="oracle"),.95,
         "nominal retrospective",(-1.83,-5.12,1.38)),
    ]
    for name,source,frame,conf,adj,expected in paired:
        if name=="FoodAPS":
            vals=100*(frame["X","full"]-frame["W","full"]-frame["X","B100"]+frame["W","B100"])
        else:
            vals=100*(frame.full-frame.B100)
        ci=bootstrap(vals,3411,4000,conf)
        assert tuple(np.round([vals.mean(),*ci],2))==expected
        add(name,source,key_hash(frame.index),"paired household" if name=="FoodAPS" else "paired user",3411,4000,f"{100*conf:g}%",adj,
            "full minus B100, cross minus W",expected[1:],ci,"Locked setting retained" if name!="FoodAPS" else "Historical harmonized replay","REPRODUCED")
    hdr="Comparison_ID Historical_Result_File Current_Result_File Query_Set_Hash Metric Aggregation Bootstrap_Seed Resampling_Unit Number_of_Draws Confidence_Level Interval_Method Adjustment Original_Lower Original_Upper Current_Lower Current_Upper Difference_Explanation Verification_Status".split()
    frame=pd.DataFrame(out,columns=hdr)
    frame.loc[frame.Verification_Status.eq("ORIGINAL_PROVENANCE_UNRESOLVED"),"Interval_Method"]="unverified"
    for path in (OUT/"BOOTSTRAP_REPLAY.csv",V11/"delivery/11_V11_BOOTSTRAP_PROVENANCE.csv"):
        frame.to_csv(path,index=False)


def redraw(draw):
    from matplotlib.lines import Line2D
    _, data, *_ = draw.panels()
    fig, (ax, ci) = draw.plt.subplots(1,2,figsize=(9.5,3.05),layout="constrained")
    ix=np.arange(len(data))
    ax.hlines(ix,data.Min,data.Max,color=draw.BLUE,lw=2.4)
    ax.scatter(data.Seen,ix,color=draw.TEAL,s=23,zorder=3)
    ax.set(yticks=ix,yticklabels=data.Task,xlabel="Capacity (Recall points)")
    ax.invert_yaxis()
    ax.legend(handles=[Line2D([],[],color=draw.BLUE,label="Mean sharp endpoints"),
                       Line2D([],[],color=draw.TEAL,marker="o",ls="",label="Observed-label capacity")],
              loc="upper center",bbox_to_anchor=(.5,-.24),frameon=False,fontsize=8)
    ci.hlines(ix,100*data.lo.astype(float),100*data.hi.astype(float),color=draw.ORANGE,lw=2)
    ci.scatter(data.Width,ix,color=draw.INK,marker="s",s=14,zorder=3)
    ci.set(yticks=ix,yticklabels=[],ylim=ax.get_ylim(),xlabel="Identification width (Recall points)")
    ci.legend(handles=[Line2D([],[],color=draw.INK,marker="s",ls="",label="Mean identification width"),
                       Line2D([],[],color=draw.ORANGE,label="95% sampling confidence interval")],
              loc="upper center",bbox_to_anchor=(.5,-.24),frameon=False,fontsize=8)
    draw.save(fig,"intervals")


def run():
    previous=module("V10_PUBLICATION/06_verified_results/recompute.py","v10_replay")
    evidence=previous.load(ROOT/"V9_FINAL_JOURNAL_MASTER/audit/generate_evidence.py","v9_evidence_for_v11")
    evidence.TEX=TEX
    scratch=V11/"10_final_review/build"
    (scratch/"delivery").mkdir(parents=True,exist_ok=True)
    evidence.V9=scratch
    evidence.numbers()
    (OUT/"NUMERICAL_REPLAY.csv").write_bytes((scratch/"delivery/07_V9_NUMERICAL_CONSISTENCY_REPORT.csv").read_bytes())
    previous.OUT=OUT
    previous.matched_and_models(evidence)
    matched_report()
    ceilings,structure,widths=ceilings_and_retail(evidence.table)
    support_and_bootstrap(widths)
    draw=evidence.load(ROOT/"V8_FINAL_JOURNAL/09_figures_tables/figures.py","v8draw_for_v11")
    draw.MANUSCRIPT=TEX
    draw.archive_figures()
    redraw(draw)
    print(ceilings.to_string(index=False))
    print(structure)


if __name__=="__main__":
    run()
