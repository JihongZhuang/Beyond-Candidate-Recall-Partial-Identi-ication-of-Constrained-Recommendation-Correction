"""Small integer references independent of the grouped network construction."""

from functools import lru_cache
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
import sys


V9 = Path(__file__).resolve().parents[1]

from solvers import breakpoints_two_group, fixed_bounds, report_side


@lru_cache(maxsize=32768)
def matches(a, f, n, m):
    """Try every skip and every still-available receiver for each donor."""
    rows = tuple(i for i,c in enumerate(f) for _ in range(c))

    @lru_cache(maxsize=None)
    def visit(i, remaining, slots):
        if slots==0 or i==len(rows):
            return 0
        best = visit(i+1,remaining,slots)
        for j,demand in enumerate(remaining):
            if demand and a[rows[i]][j]:
                next_demand = remaining[:j]+(demand-1,)+remaining[j+1:]
                best = max(best,1+visit(i+1,next_demand,slots-1))
        return best

    return visit(0,n,m)


def completions(inventory,total,pins):
    return [
        v for v in product(*(range(c+1) for c in inventory))
        if sum(v)==total and all(v[j]==c for j,c in pins)
    ]


def direct_cuts(graph,f,n):
    def cost(mask):
        out = [i for i,on in enumerate(mask) if not on]
        reachable = [j for j in range(len(n)) if any(on and graph[i][j] for i,on in enumerate(mask))]
        return sum(f[i] for i in out)+sum(n[j] for j in reachable)

    return min(cost(mask) for mask in product((0,1),repeat=len(f)))


def run():
    graphs = [((a,b),(c,d)) for a,b,c,d in product((0,1),repeat=4)]
    fixed = uniform = cases = witnesses = joint = dominance = accounting = 0
    possible = [(p,q) for p in (0,1) for q in (2,3)]
    for allowed, labels, budget in product(graphs,product((0,1),repeat=4),range(3)):
        edges=[(p,q) for p,q in possible if allowed[p][q-2]]
        best = best_positive = 0
        for size in range(budget+1):
            for pack in combinations(edges,size):
                old,new={p for p,_ in pack},{q for _,q in pack}
                if len(old)!=size or len(new)!=size:
                    continue
                output=({0,1}-old)|new
                hit=sum(labels[i] for i in output)-labels[0]-labels[1]
                delta=sum(labels[q]-labels[p] for p,q in pack)
                assert hit==delta
                best=max(best,hit)
                if all(labels[q]>labels[p] for p,q in pack):
                    best_positive=max(best_positive,hit)
                accounting+=1
        assert best==best_positive
    for graph, f, n in product(graphs,product(range(3),repeat=2),product(range(3),repeat=2)):
        full = direct_cuts(graph,f,n)
        for m in range(5):
            assert matches(graph,f,n,m)==min(m,full)
            fixed+=1
    for graph,f,H,m in product(graphs,product(range(3),repeat=2),range(4),range(5)):
        dmin=min(sum(f[i] for i in range(2) if graph[i][j]) for j in range(2))
        active=sum(f[i] for i in range(2) if any(graph[i]))
        identified = True
        for N in range(H+1):
            values={matches(graph,f,(x,N-x),m) for x in range(N+1)}
            assert min(values)==min(m,N,dmin)
            assert max(values)==min(m,N,active)
            identified &= len(values)==1
        assert identified==(dmin>=min(m,H,active))
        uniform+=1
    rng=Random(90781)
    W=((1,0),(0,1))
    RE=((0,1),(0,0))
    ER=((0,0),(1,0))
    for pins_mode,index in product(("fixed","latent","receivers_pinned","both_pinned"),range(160)):
        g=2+(index%2)
        a,u=[tuple(rng.randrange(3) for _ in range(g)) for _ in range(2)]
        fv=tuple(rng.randrange(x+1) for x in a)
        nv=tuple(rng.randrange(x+1) for x in u)
        fp = tuple(enumerate(fv)) if pins_mode in ("fixed","receivers_pinned") else \
             ((0,fv[0]),) if pins_mode=="both_pinned" else ()
        np = ((0,nv[0]),) if "pinned" in pins_mode else ()
        graph=tuple(tuple(rng.randrange(2) for _ in range(g)) for _ in range(g))
        fs=completions(a,sum(fv),fp)
        ns=completions(u,sum(nv),np)
        budget=rng.randrange(5)
        values=[matches(graph,f,n,budget) for f,n in product(fs,ns)]
        bounds=fixed_bounds(graph,report_side(a,sum(fv),fp),report_side(u,sum(nv),np),budget)
        assert tuple(v for v,_ in bounds)==(min(values),max(values))
        for value,(f,n) in bounds:
            assert f in fs and n in ns and matches(graph,f,n,budget)==value
            witnesses+=1
        cases+=1
        if g==2:
            for f in fs:
                contrast=[max(matches(RE,f,n,budget),matches(ER,f,n,budget))-matches(W,f,n,budget) for n in ns]
                ends=breakpoints_two_group(f,report_side(u,sum(nv),np),budget)
                assert tuple(v for v,_ in ends)==(min(contrast),max(contrast))
                assert all(n in ns and contrast[ns.index(n)]==v for v,(_,n) in ends)
                joint+=1
    for a,b,x,y,m in product(range(5),repeat=5):
        f,n=(a,b),(x,y)
        strict=max(matches(RE,f,n,m),matches(ER,f,n,m))>matches(W,f,n,m)
        expected=(a>b and min(a,y,m)>x+b) or (b>a and min(b,x,m)>y+a)
        assert strict==expected
        dominance+=1
    values={
        "signed_hit_accounting_matchings":accounting,
        "fixed_graph_flow_and_cut_comparisons":fixed,"uniform_inventory_cases":uniform,
        "partly_disclosed_and_latent_reports":cases,"valid_attaining_witnesses":witnesses,
        "joint_breakpoint_comparisons":joint,"dominance_cases":dominance,"disagreements":0,
    }
    (V9/"02_mathematical_patches/INDEPENDENT_THEOREM_CHECKS.json").write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(values,indent=2))


if __name__=="__main__":
    run()

