"""Exact hit-unit solvers for a fixed permission graph and two-family contrasts."""
import itertools
from numbers import Integral
from fractions import Fraction
from math import ceil, floor
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow


def report_side(inventory, total, pins=()):
    entries = tuple(pins.items() if hasattr(pins, "items") else pins)
    if not nonnegative_integer(total) or any(not nonnegative_integer(x) for x in inventory):
        raise ValueError("Inventories and totals must be nonnegative integers")
    if any(not nonnegative_integer(i) or not nonnegative_integer(v) for i,v in entries):
        raise ValueError("Pins need integer indices and counts")
    pins = dict(entries)
    if len(pins) != len(entries):
        raise ValueError("Duplicate pin")
    if any(not 0 <= i < len(inventory) for i in pins) or any(
        c < 0 for c in inventory
    ) or any(not 0 <= value <= inventory[i] for i,value in pins.items()):
        raise ValueError("Incompatible report")
    free = tuple(i for i in range(len(inventory)) if i not in pins)
    residual = total-sum(pins.values())
    if not 0 <= residual <= sum(inventory[i] for i in free):
        raise ValueError("Incompatible report")
    return inventory, pins, free, residual


def placements(side):
    inventory,pins,free,total = side
    for values in itertools.product(*(range(min(inventory[i],total)+1) for i in free)):
        if sum(values) == total:
            count = dict(zip(free, values)) | pins
            yield tuple(count[i] for i in range(len(inventory)))


def pad(side, lower, preferred=()):
    caps,fixed,free,total = side
    count=list(lower)
    for i,v in fixed.items():
        assert 0 <= count[i]<=v
        count[i]=v
    delta=total-sum(count[i] for i in free)
    assert delta>=0
    first = set(preferred)
    order = itertools.chain((i for i in free if i in first),
                            (i for i in free if i not in first))
    for i in order:
        add=min(delta,caps[i]-count[i])
        count[i]+=add
        delta-=add
    assert delta==0
    return tuple(count)


def group_flow(graph, f, n):
    """Grouped flow with known vertex counts. Return hit capacity and block flow."""
    v,w=len(f),len(n)
    sk=1+v+w
    cap=np.zeros((sk+1,sk+1),dtype=np.int64)
    cap[0,1:1+v]=f
    cap[1+v:sk,sk]=n
    cap[1:1+v,1+v:sk]=np.asarray(graph)*(1+min(sum(f),sum(n)))
    result=maximum_flow(csr_matrix(cap),0,sk,method="dinic")
    cross=result.flow[1:1+v,1+v:sk].toarray()
    return int(result.flow_value),cross


def item_match(graph, f, n):
    """Individual item assignment by augmenting paths, independent of grouped flow."""
    left=[i for i,k in enumerate(f) for _ in range(k)]
    right=[j for j,k in enumerate(n) for _ in range(k)]
    out={}
    def visit(u,visited):
        for v,j in enumerate(right):
            if graph[left[u]][j] and v not in visited:
                visited.add(v)
                if v not in out or visit(out[v],visited):
                    out[v]=u
                    return True
        return False
    for u in range(len(left)):
        visit(u,set())
    assert len(set(out.values()))==len(out)
    return [(u,v) for v,u in sorted(out.items())]


def shared_flow(graph, donor, receiver):
    a,fp,fq,dr=donor
    u,npins,nq,nr=receiver
    l,r=len(a),len(u)
    ld,rr,rq,t=2,2+l,2+l+r,3+l+r
    net=np.zeros((t+1,t+1),dtype=np.int64)
    net[0,1],net[rq,t]=dr,nr
    for i,v in fp.items(): net[0,ld+i]=v
    for i in fq: net[1,ld+i]=a[i]
    for j,v in npins.items(): net[rr+j,t]=v
    for j in nq: net[rr+j,rq]=u[j]
    net[ld:rr,rr:rq]=np.asarray(graph)*(1+min(dr+sum(fp.values()),nr+sum(npins.values())))
    res=maximum_flow(csr_matrix(net),0,t,method="dinic")
    blocks=res.flow[ld:rr,rr:rq].toarray()
    f=pad(donor,blocks.sum(axis=1))
    n=pad(receiver,blocks.sum(axis=0))
    return int(res.flow_value),(f,n)


def fixed_bounds(graph, donor, receiver, m):
    """Sharp endpoints with a completion witness for each."""
    a,fp,fq,dr=donor
    u,npins,nq,nr=receiver
    best=None
    for mask in range(1<<len(a)):
        S={i for i in range(len(a)) if mask&(1<<i)}
        J={j for j in range(len(u)) if any(graph[i][j] for i in S)}
        capacity=sum(value for i,value in fp.items() if i not in S)
        capacity+=max(0,dr-sum(a[i] for i in fq if i in S))
        capacity+=sum(value for j,value in npins.items() if j in J)
        capacity+=max(0,nr-sum(u[j] for j in nq if j not in J))
        if best is None or capacity<best[0]:
            best=(capacity,S,J)
    bound,S,J=best
    f=pad(donor,[0]*len(a),S)
    n=pad(receiver,[0]*len(u),set(range(len(u)))-J)
    hi,witness=shared_flow(graph,donor,receiver)
    return (min(m,bound),(f,n)),(min(m,hi),witness)


def permits(family,k):
    if family=="W":
        return tuple(tuple(int(i==j) for j in range(k)) for i in range(k))
    if family=="X2":
        return tuple(tuple(int(i!=j) for j in range(k)) for i in range(k))
    if family=="J":
        return ((1,)*k,)*k
    raise ValueError("A single graph is defined only for W, X2 and J")


def exclusive(f,n,m):
    return min(m,max((min(fi,nj) for i,fi in enumerate(f) for j,nj in enumerate(n) if i!=j),default=0))


def exclusive_bounds(donor, receiver, m):
    """Per-donor threshold feasibility for a single direction chosen per query."""
    u,pins,free,residual=receiver
    if not pins and not donor[2]:
        f = next(placements(donor))
        return exclusive_threshold_bounds(permits("X2",len(f)),f,u,residual,m)
    lowest,highest=None,None
    for f in placements(donor):
        limits=[max((fi for i,fi in enumerate(f) if i!=j),default=0) for j in range(len(u))]
        for t in range(m+1):
            if t==m:
                lower_witness=pad(receiver,[0]*len(u))
                break
            if any(min(limits[j],value)>t for j,value in pins.items()):
                continue
            caps=tuple(min(uj,t) if limits[j]>t and j in free else uj for j,uj in enumerate(u))
            if residual<=sum(caps[j] for j in free):
                lower_witness=pad((caps,pins,free,residual),[0]*len(u))
                break
        low=(exclusive(f,lower_witness,m),(f,lower_witness))
        if lowest is None or low[0]<lowest[0]:
            lowest=low
        def amount(j):
            return pins[j] if j in pins else min(u[j],residual)
        j=max(range(len(u)),key=lambda j:min(limits[j],amount(j)))
        up_n=pad(receiver,[0]*len(u),{j})
        high=(exclusive(f,up_n,m),(f,up_n))
        if highest is None or high[0]>highest[0]:
            highest=high
    return lowest,highest


def families(f,n,m):
    """Exact complete block forms, including a joint exclusive-X contrast."""
    D,N=sum(f),sum(n)
    w=min(m,sum(min(fi,ni) for fi,ni in zip(f,n)))
    x=exclusive(f,n,m)
    x2=min(m,D,N,min(D+N-fi-ni for fi,ni in zip(f,n)))
    j=min(m,D,N)
    return w,x,x2,j,x-w


def breakpoints_two_group(f, receiver, m):
    """Witness-attained W/X contrast, with only boundedly many exact split points."""
    u,pins,_,total=receiver
    N=total+sum(pins.values())
    lo,hi=max(0,N-u[1]),min(u[0],N)
    for j,count in pins.items():
        x=count if j==0 else N-count
        lo,hi=max(lo,x),min(hi,x)
    assert lo<=hi
    a,b=f
    ab=lambda x:min(a,N-x)
    ba=lambda x:min(b,x)
    def within(x):
        return min(a,x)+min(b,N-x)
    def cross(x):
        return max(ab(x),ba(x))
    def split_at(points, functions):
        ordered=sorted(points)
        for left,right in zip(ordered,ordered[1:]):
            for function in functions:
                y0,y1=function(left),function(right)
                if y0*y1<0:
                    points.add(left-y0*(right-left)/(y1-y0))
        return points
    p={Fraction(x) for x in {lo,hi,a,b,N-a,N-b} if lo<=x<=hi}
    p=split_at(p,[lambda x:ab(x)-ba(x)])
    p=split_at(p,[lambda x:within(x)-m,lambda x:cross(x)-m])
    integers={lo,hi}
    p=sorted(p)
    for left,right in zip(p,p[1:]):
        if ceil(left)<=floor(right):
            integers.update((ceil(left),floor(right)))
    realized=[(families(f,(i,N-i),m)[4],(f,(i,N-i))) for i in sorted(integers)]
    return min(realized,key=lambda x:x[0]),max(realized,key=lambda x:x[0])


def nonnegative_integer(value):
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)) and value >= 0


def verify_graph(A,g):
    if not g or len(A)!=g or any(len(row)!=g for row in A) or any(
            cell not in (0,1) for row in A for cell in row):
        raise ValueError("Expected a binary square permission graph with at least one group")


def validate_report(*, a, u, A, K, h, c, y, m, donor_pins=(), receiver_pins=(),
                    outside_target_slots=None):
    """Validate a complete report before optimizing its compatible counts.

    None denotes a maintained outside-support target domain without a finite
    reported inventory. A supplied bound is on the evaluation target universe,
    which may contain items outside the legal retrieval catalogue.
    """
    verify_graph(A,len(a))
    if len(u)!=len(a) or any(not nonnegative_integer(x) for x in (K,h,c,y,m)):
        raise ValueError("Report dimensions or integer totals are invalid")
    if y==0 or any(not nonnegative_integer(x) for x in (*a,*u)):
        raise ValueError("Report requires positive target size and integer inventories")
    if sum(a)!=K or not h<=K or not h<=c<=y:
        raise ValueError("Inconsistent head or candidate totals")
    if outside_target_slots is not None and (not nonnegative_integer(outside_target_slots)
                                              or y-c>outside_target_slots):
        raise ValueError("Outside-support targets exceed their declared universe")
    return report_side(tuple(a),K-h,donor_pins), report_side(tuple(u),c-h,receiver_pins)


def fixed_report_bounds(**report):
    """Algorithm 2, including validation of report-level quantities."""
    donor, receiver = validate_report(**report)
    return fixed_bounds(report["A"],donor,receiver,report["m"])


def exclusive_threshold_bounds(A,f,u,N,m):
    """Fixed donors, no receiver pins, and at most one allowed off-diagonal direction."""
    verify_graph(A,len(f))
    if len(u)!=len(f) or any(not nonnegative_integer(x) for x in (*f,m)):
        raise ValueError("Invalid fixed donor vector, cap or receiver dimensions")
    receiver = report_side(tuple(u),N)
    limits = [max((fi for i,fi in enumerate(f) if i!=j and A[i][j]),default=0)
              for j in range(len(u))]
    def constrained(t):
        return tuple(min(uj,t) if dj>t else uj for uj,dj in zip(u,limits))
    lo,hi = 0,m
    while lo<hi:
        mid=(lo+hi)//2
        if N<=sum(constrained(mid)):
            hi=mid
        else:
            lo=mid+1
    lower_receiver = receiver if lo==m else report_side(constrained(lo),N)
    high_j = max(range(len(u)),key=lambda j:min(limits[j],u[j],N))
    high = min(m,limits[high_j],u[high_j],N)
    return (lo,(tuple(f),pad(lower_receiver,[0]*len(u)))), (
        high,(tuple(f),pad(receiver,[0]*len(u),{high_j})))


def grouped_certificate(A,f,n,m):
    """Algorithm 1, with a clipped grouped witness and the uncapped minimum cut."""
    verify_graph(A,len(f))
    if len(n)!=len(f) or any(not nonnegative_integer(x) for x in (*f,*n,m)):
        raise ValueError("Invalid group inventories or edit budget")
    value,flow=group_flow(A,f,n)
    donors={i for i,cap in enumerate(f) if flow[i].sum()<cap}
    receivers=set()
    while True:
        next_receivers={j for j in range(len(n)) if any(A[i][j] for i in donors)}
        next_donors=donors|{i for i in range(len(f)) if any(flow[i,j]>0 for j in next_receivers)}
        if next_donors==donors and next_receivers==receivers:
            break
        donors,receivers=next_donors,next_receivers
    result=flow.copy()
    excess=max(0,value-m)
    for i,j in zip(*result.nonzero()):
        extra=min(excess,int(result[i,j]))
        result[i,j]-=extra
        excess-=extra
    return min(m,value),result,tuple(sorted(donors)),value
