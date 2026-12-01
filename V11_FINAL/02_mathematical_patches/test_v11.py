"""Independent enumeration and input-contract checks for V11."""
from itertools import product
import json
from pathlib import Path

from solvers import (exclusive_threshold_bounds, fixed_report_bounds, grouped_certificate,
                     item_match, permits, validate_report)

ROOT = Path(__file__).resolve().parent


def run():
    base = dict(a=(2, 1), u=(1, 2), A=((0, 1), (1, 0)), K=3, h=1, c=2, y=4, m=1,
                outside_target_slots=2)
    assert fixed_report_bounds(**base)[1][0] == 1
    assert fixed_report_bounds(**{**base, "outside_target_slots": None})[1][0] == 1
    assert fixed_report_bounds(**{**base, "h":3,"c":3})[1][0] == 0
    assert fixed_report_bounds(**{**base, "m":0})[1][0] == 0
    assert fixed_report_bounds(**base, donor_pins={0:2,1:0}, receiver_pins={0:1,1:0})[1][0] == 0
    invalid = [
        {"K":4}, {"h":-1}, {"h":4}, {"c":0}, {"c":5}, {"y":0}, {"m":-1}, {"m":1.5},
        {"u":(0,0)}, {"u":(-1,2)}, {"a":(1,2.0)}, {"A":((0,1),)}, {"A":((0,2),(1,0))},
        {"outside_target_slots":1}, {"outside_target_slots":1.5}, {"receiver_pins":{1:1.0}},
        {"receiver_pins":{0:2}}, {"donor_pins":{0:0}}, {"donor_pins":[(0,1),(0,2)]}, {"y":True},
        {"receiver_pins":{2:0}}, {"a": (2,1,0)}, {"u": ()},
    ]
    for patch in invalid:
        try:
            fixed_report_bounds(**(base | patch))
        except ValueError:
            pass
        else:
            raise AssertionError(patch)

    threshold_count = witness_count = single_count = certificate_count = 0
    for g in (1, 2, 3):
        if g < 3:
            graphs = [tuple(tuple(bits[g*i+j] for j in range(g)) for i in range(g))
                      for bits in product(range(2), repeat=g*g)]
        else:
            graphs = [permits(x,g) for x in ("W","X2","J")] + [((0,1,0),(0,0,0),(0,1,0))]
        allocations = list(product(range(3),repeat=g))
        for A,f,u in product(graphs,allocations,allocations):
            for N in range(sum(u)+1):
                candidates = [n for n in allocations if sum(n)==N and all(x<=y for x,y in zip(n,u))]
                for m in range(4):
                    def direct(n):
                        pairs = [min(f[i],n[j]) for i in range(g) for j in range(g) if i!=j and A[i][j]]
                        return min(m,max(pairs,default=0))
                    brute = list(map(direct,candidates))
                    lo,hi = exclusive_threshold_bounds(A,f,u,N,m)
                    assert (lo[0],hi[0]) == (min(brute),max(brute))
                    for endpoint, (fw,nw) in (lo,hi):
                        assert fw==f and nw in candidates and direct(nw)==endpoint
                        witness_count+=1
                    threshold_count+=1
                    if N==1:
                        reach = [int(any(A[i][j] and f[i] for i in range(g))) for j in range(g) if u[j]]
                        expected = (min(reach),max(reach)) if m else (0,0)
                        actual = [min(m,len(item_match(A,f,n))) for n in candidates]
                        assert (min(actual),max(actual))==expected
                        single_count+=1
            hit, block, cut, uncapped = grouped_certificate(A,f,u,1)
            assert hit == min(1,len(item_match(A,f,u))) and block.sum()==hit
            assert uncapped==len(item_match(A,f,u))
            neighbors = {j for j in range(g) if any(A[i][j] for i in cut)}
            assert sum(f[i] for i in range(g) if i not in cut)+sum(u[j] for j in neighbors)==uncapped
            certificate_count+=1
    assert grouped_certificate(permits("W",2),(4,5),(7,2),8)[0] == 6
    record=dict(invalid_reports_rejected=len(invalid), valid_report_boundary_cases=5,
                threshold_cases=threshold_count, attaining_threshold_witnesses=witness_count,
                single_target_flow_cases=single_count, grouped_certificates=certificate_count,
                figure2_hits=6, disagreements=0)
    (ROOT/"V11_PATCH_TESTS.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(record)


if __name__=="__main__":
    run()
