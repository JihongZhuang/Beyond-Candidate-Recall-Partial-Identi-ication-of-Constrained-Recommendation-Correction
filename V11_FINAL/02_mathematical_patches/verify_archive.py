"""Independent item-level, grouped-flow and complete-completion checks."""
import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import pandas as pd

V7=Path(__file__).resolve().parents[1]
if (V7/"theory_solvers").is_dir():
    sys.path.insert(0,str(V7/"theory_solvers"))

from solvers import (breakpoints_two_group, exclusive, exclusive_bounds, families, fixed_bounds,
                     group_flow, item_match, permits, placements, report_side)


def feasible(inv,T,pins):
    return [q for q in product(*(range(v+1) for v in inv))
            if sum(q)==T and all(q[i]==v for i,v in pins)]


def witness(graph, counts, cap, endpoint):
    f,n=counts
    flow,arcs=group_flow(graph,f,n)
    assert (arcs.sum(axis=1)<=f).all() and (arcs.sum(axis=0)<=n).all()
    assert arcs.sum()==flow and all(arcs[i,j]==0 for i in range(len(f)) for j in range(len(n)) if not graph[i][j])
    pairs=item_match(graph,f,n)
    assert min(cap,len(pairs))==min(cap,flow)==endpoint


def synthetic():
    start=perf_counter()
    rng=random.Random(20261127)
    expanded=0
    fixed_witnesses=0
    x_witnesses=0
    breakpoint_cases=0
    for i in range(1600):
        k=1+i%4
        a=tuple(rng.randrange(4) for _ in range(k))
        u=tuple(rng.randrange(4) for _ in range(k))
        fp=tuple(rng.randrange(v+1) for v in a)
        npins=tuple(rng.randrange(v+1) for v in u)
        pins_f=tuple((j,v) for j,v in enumerate(fp) if rng.random()<.45)
        pins_n=tuple((j,v) for j,v in enumerate(npins) if rng.random()<.45)
        m=rng.randrange(7)
        graph=tuple(tuple(rng.randrange(2) for _ in range(k)) for _ in range(k))
        donor=report_side(a,sum(fp),pins_f)
        receiver=report_side(u,sum(npins),pins_n)
        f_values=feasible(a,sum(fp),pins_f)
        n_values=feasible(u,sum(npins),pins_n)
        assert list(placements(donor))==f_values and list(placements(receiver))==n_values
        qs=list(product(f_values,n_values))
        for block in (graph,permits("X2",k)):
            expected=[]
            for f,n in qs:
                expected.append(min(m,len(item_match(block,f,n))))
                check,_=group_flow(block,f,n)
                assert min(m,check)==expected[-1]
            actual=fixed_bounds(block,donor,receiver,m)
            assert tuple(x[0] for x in actual)==(min(expected),max(expected))
            for value,counts in actual:
                assert counts in qs
                witness(block,counts,m,value)
                fixed_witnesses+=1
            expanded+=len(qs)
        ref=[]
        for f,n in qs:
            physical=max((len(item_match(tuple(tuple(int(ii==r and jj==s) for jj in range(k))
                                               for ii in range(k)), f,n))
                          for r in range(k) for s in range(k) if r!=s),default=0)
            assert exclusive(f,n,m)==min(m,physical)
            assert families(f,n,m)[2]==min(m,len(item_match(permits("X2",k),f,n)))
            ref.append(min(m,physical))
        result=exclusive_bounds(donor,receiver,m)
        assert tuple(x[0] for x in result)==(min(ref),max(ref))
        for value,counts in result:
            assert counts in qs and ref[qs.index(counts)]==value
            x_witnesses+=1
        if k==2:
            for f in f_values:
                true=[families(f,n,m)[4] for n in n_values]
                bounds=breakpoints_two_group(f,receiver,m)
                assert tuple(x[0] for x in bounds)==(min(true),max(true))
                for value,(_,n) in bounds:
                    assert n in n_values and families(f,n,m)[4]==value
                breakpoint_cases+=1

    # (name, graph, a, u, D, N, donor pins, receiver pins, m, expected interval)
    W=permits("W",2)
    test=[
        ("m=0", W,(1,1),(1,1),2,2,(),(),0,(0,0)),
        ("D=0", W,(2,1),(1,2),0,2,(),(),2,(0,0)),
        ("N=0", W,(2,1),(1,2),2,0,(),(),2,(0,0)),
        ("One group", ((1,),),(3,),(4,),2,3,(),(),2,(2,2)),
        ("Empty inventory", W,(0,0),(0,0),0,0,(),(),2,(0,0)),
        ("All disclosed", W,(1,1),(2,1),1,1,((0,1),(1,0)),((0,0),(1,1)),2,(0,0)),
        ("None disclosed", W,(1,1),(1,1),1,1,(),(),1,(0,1)),
        ("Zero free mass", W,(1,0),(4,1),1,1,((0,1),),((1,1),),2,(0,0)),
        ("Isolated receiver", ((1,0),(1,0)),(1,1),(0,1),2,1,(),(),2,(0,0)),
        ("Isolated donor", ((0,0),(1,1)),(1,0),(1,1),1,2,(),(),2,(0,0)),
        ("Saturation", W,(2,2),(3,2),4,4,(),(),1,(1,1)),
        ("Pins on both sides", W,(2,2),(2,2),2,2,((0,0),),((1,2),),2,(2,2)),
    ]
    for name,graph,a,u,D,N,pf,pn,m,expected in test:
        result=fixed_bounds(graph,report_side(a,D,pf),report_side(u,N,pn),m)
        assert tuple(i[0] for i in result)==expected,name
    try:
        report_side((1,1),1,((0,2),))
    except ValueError:
        pass
    else:
        raise AssertionError("Inconsistent report did not raise an incompatible-report error")
    assert exclusive((1,1),(1,1),2)==1 and families((1,1),(1,1),2)[2]==2
    possible=[(1,0),(0,1)]
    results=[[min((1,1)[i],n[1-i]) for i in range(2)] for n in possible]
    assert min(map(max,results))==1 and max(map(min,zip(*results)))==0
    return {"report_cases":1600,"seed":20261127,"fixed_graph_completions":expanded,
            "fixed_endpoint_certificates":fixed_witnesses,"exclusive_endpoint_witnesses":x_witnesses,
            "two_group_breakpoint_checks":breakpoint_cases,"boundary_checks":len(test)+3,
            "elapsed_s":perf_counter()-start}


def archived(root):
    start=perf_counter()
    p=root/"STRUCTURAL_IDENTIFIABILITY_V4/09_historical_experiments/per_query_bounds.parquet"
    keys=["dataset","user","base","support","edit_budget","a","u","f","n"]
    raw=pd.read_parquet(p,filters=[("information_level","==","Z2")],
                        columns=keys+["scope","lower_bound","upper_bound","information_level"])
    w=raw.pivot(index=keys,columns="scope",values=["lower_bound","upper_bound"])
    changed=[]
    checked=0

    @lru_cache(maxsize=18000)
    def calculate(a,u,f,n,m):
        all_n=list(placements(report_side(u,sum(n))))
        delta=[families(f,v,m)[4] for v in all_n]
        def worst(j):
            cells={}
            for r,d in zip(all_n,delta):
                cells.setdefault(r[j],[]).append(d)
            return max(max(x)-min(x) for x in cells.values())
        chose=min(range(len(u)),key=lambda j:(worst(j),j))
        donor=report_side(a,sum(f),enumerate(f))
        recv=report_side(u,sum(n),((chose,n[chose]),))
        gs={}
        for name in ("W","X2","J"):
            ends=fixed_bounds(permits(name,len(a)),donor,recv,m)
            gs[name]=tuple(x[0] for x in ends)
        xends=exclusive_bounds(donor,recv,m)
        gs["X"]=tuple(x[0] for x in xends)
        vals=[r for v,r in zip(all_n,delta) if v[chose]==n[chose]]
        gs["delta"]=(min(vals),max(vals))
        if len(f)==2:
            assert tuple(x[0] for x in breakpoints_two_group(f,recv,m))==gs["delta"]
        return gs

    for key,record in w.iterrows():
        _,_,_,_,m,*counts=key
        vectors=[tuple(map(int,v.split(","))) for v in counts]
        for family,found in calculate(*vectors,m).items():
            expected=(int(record["lower_bound",family]),int(record["upper_bound",family]))
            checked+=1
            if expected!=found:
                changed.append({"contract":repr(key),"family":family,"before":expected,"after":found})
    return {"query_contracts":len(w),"endpoint_pairs":checked,
            "disagreements":len(changed),"elapsed_s":perf_counter()-start}, changed


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--archive-root",type=Path,default=V7.parent)
    ap.add_argument("--synthetic-only",action="store_true")
    output=V7/("03_mathematical_verification" if (V7/"03_mathematical_verification").is_dir() else "results")
    ap.add_argument("--output",type=Path,default=output/"verification.json")
    args=ap.parse_args()
    facts={"synthetic":synthetic()}
    if not args.synthetic_only:
        stats,changed=archived(args.archive_root)
        facts["archived_Z2"]=stats
        if changed:
            args.output.with_name("disagreements.json").write_text(json.dumps(changed,indent=2),encoding="utf8")
    args.output.write_text(json.dumps(facts,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(facts,indent=2))
    assert facts.get("archived_Z2",{}).get("disagreements",0)==0


if __name__=="__main__":
    main()
