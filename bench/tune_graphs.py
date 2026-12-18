"""Re-tune for the CUDA-graph engine: baseline at the measured eager T4 costs, optimized at the measured
graph costs (both from results/random_t4.json), official points per trace with guards.

    python bench/tune_graphs.py 0 60      # tuning seeds
    python bench/tune_graphs.py 100 160   # held-out seeds
"""
import itertools, math, statistics, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
from bench.driver import replay
from bench.metrics import summarize, trace_points
from bench.traces import random_burst, random_pressure, synthetic_public
from dotc.engine import Engine
from dotc.policy import BaselinePolicy, TwoClockPolicy
from dotc.sim import CostModel, SimExecutor, VirtualClock, sim_oracle
EAGER=CostModel(decode_base=34.7, chunk_base=36.4-0.21*128)
GRAPH=CostModel(decode_base=21.8, chunk_base=34.2-0.21*128, head_skip_per_tok=4.5/128)
def run(fx,pol,reuse,cost,fam):
    c=VirtualClock(); e=Engine(SimExecutor(c,cost),pol,reuse=reuse); r=replay(fx,e,c)
    o={q["request_id"]:sim_oracle(q["prompt_ids"],q["output_tokens"]) for q in fx}
    return summarize(r,o,fam)
seeds=range(int(sys.argv[1]),int(sys.argv[2]))
traces=[("burst",random_burst(s)) for s in seeds]+[("pressure",random_pressure(s)) for s in seeds]
pb,pp=synthetic_public(); pub=[("burst",pb),("pressure",pp)]
base=[run(fx,BaselinePolicy(),False,EAGER,f) for f,fx in traces]
pbase=[run(fx,BaselinePolicy(),False,EAGER,f) for f,fx in pub]
GRID=dict(own_decode=[False,True],tier_ms=[0.0,50.0],junior_factor=[3.0,6.0])
out=[]
for vals in itertools.product(*GRID.values()):
    kw=dict(zip(GRID,vals))
    pts={"burst":[],"pressure":[]}; fails=0
    for (f,fx),b in zip(traces,base):
        p,why=trace_points([b]*3,[run(fx,TwoClockPolicy(**kw),True,GRAPH,f)]*3,f); pts[f].append(p); fails+=why!="ok"
    pu=sum(trace_points([b]*3,[run(fx,TwoClockPolicy(**kw),True,GRAPH,f)]*3,f)[0] for (f,fx),b in zip(pub,pbase))
    out.append((statistics.mean(pts["burst"])+statistics.mean(pts["pressure"]),statistics.mean(pts["burst"]),statistics.mean(pts["pressure"]),fails,pu,kw))
for o in sorted(out,key=lambda o:-o[0])[:8]: print(f"{o[0]:6.2f} B{o[1]:6.2f} P{o[2]:6.2f} fails {o[3]} pub {o[4]:5.2f} {o[5]}")
d=[o for o in out if o[5]==dict(own_decode=True,tier_ms=50.0,junior_factor=3.0)][0]
print("new default:",f"{d[0]:6.2f} B{d[1]:6.2f} P{d[2]:6.2f} fails {d[3]} pub {d[4]:5.2f}")
