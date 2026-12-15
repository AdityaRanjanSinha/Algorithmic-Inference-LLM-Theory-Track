"""Re-tune the two-clock scheduler's knobs on the simulator with T4 costs.

    python -m bench.tune

Cost models: the measured eager T4 costs (decode 33.9 ms, 128-chunk 33.4 ms) and two guesses for the
CUDA-graph engine (decode cheaper, chunk now limited by GPU maths). For each knob setting, score = simulated
official latency points (of 40) on 60 random Burst + 60 random Pressure traces, with guards. We pick the setting
with the best AVERAGE over the cost models (robust), and report its worst case too.
"""
import itertools
import math
import statistics

from bench.simulate import evaluate
from bench.traces import random_burst, random_pressure, synthetic_public
from dotc.policy import BaselinePolicy, TwoClockPolicy
from dotc.sim import CostModel

COSTS = {
    "T4 eager (measured)": CostModel(decode_base=33.9, decode_per_ctx=0.0, chunk_base=33.4 - 0.21 * 128),
    "T4 graphs, guess A": CostModel(decode_base=12.0, decode_per_ctx=0.004, chunk_base=27.0 - 0.17 * 128, chunk_per_tok=0.17),
    "T4 graphs, guess B": CostModel(decode_base=16.0, decode_per_ctx=0.004, chunk_base=22.0 - 0.13 * 128, chunk_per_tok=0.13),
}
GRID = dict(chunk_allowance=[1.0, 1.5, 2.0], junior_factor=[3.0, 6.0, math.inf],
            junior_alone_factor=[1.0, 1.5], slot_freeing=[True, False])


def main():
    traces = [("burst", random_burst(s)) for s in range(60)] + [("pressure", random_pressure(s)) for s in range(60)]
    pb, pp = synthetic_public()
    keys = list(GRID)
    variants = {}
    for vals in itertools.product(*GRID.values()):
        kw = dict(zip(keys, vals))
        name = ", ".join(f"{k}={v}" for k, v in kw.items())
        variants[name] = ((lambda kw=kw: TwoClockPolicy(**kw)), True)
    scores = {n: [] for n in variants}
    public = {n: [] for n in variants}
    for cname, cost in COSTS.items():
        res, _ = evaluate(variants, traces, cost)
        pub, _ = evaluate(variants, [("burst", pb), ("pressure", pp)], cost)
        for n, (b, p, fails) in res.items():
            scores[n].append(b + p - 1000 * len(fails))
            public[n].append(pub[n][0] + pub[n][1])
    ranked = sorted(scores, key=lambda n: statistics.mean(scores[n]), reverse=True)
    default = "chunk_allowance=1.0, junior_factor=6.0, junior_alone_factor=1.0, slot_freeing=True"
    print("cost models:", ", ".join(COSTS))
    print("rank  mean   worst  | per cost model (random suite, of 40) | public pair mean | setting")
    for i, n in enumerate(ranked[:10]):
        print(f"{i + 1:4d} {statistics.mean(scores[n]):6.2f} {min(scores[n]):6.2f}  | "
              + " ".join(f"{x:5.2f}" for x in scores[n]) + f" | {statistics.mean(public[n]):5.2f} | {n}")
    r = ranked.index(default) + 1
    print(f"current default ranks {r}: mean {statistics.mean(scores[default]):.2f}, "
          + " ".join(f"{x:5.2f}" for x in scores[default]) + f" | public {statistics.mean(public[default]):.2f}")


if __name__ == "__main__":
    main()
