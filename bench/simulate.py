"""Compare scheduling policies on a virtual clock (no GPU needed).

    python -m bench.simulate                # public traces + 40 random traces per family
    python -m bench.simulate --decode 30 --chunk-per-tok 0.25    # other cost assumptions

Prints, per policy, the simulated official latency points (out of 40) with guards and exactness,
so a policy is only "better" if it also keeps makespan and TTFT within 125% of the baseline.
"""
from __future__ import annotations

import argparse
import statistics

from bench.driver import replay
from bench.metrics import summarize, trace_points
from bench.traces import random_burst, random_pressure, synthetic_public
from dotc.engine import Engine
from dotc.policy import BaselinePolicy, TwoClockPolicy
from dotc.sim import CostModel, SimExecutor, VirtualClock, sim_oracle


def run_sim(fixture, policy_factory, reuse, cost, family):
    clock = VirtualClock()
    eng = Engine(SimExecutor(clock, cost), policy_factory(), reuse=reuse)
    run = replay(fixture, eng, clock)
    oracle = {r["request_id"]: sim_oracle(r["prompt_ids"], r["output_tokens"]) for r in fixture}
    s = summarize(run, oracle, family)
    s["counters"] = dict(eng.counters)
    return s


VARIANTS = {
    # name: (policy factory, prefix reuse on?)
    "baseline (reference)": (BaselinePolicy, False),
    "ablation = baseline policy + reuse": (BaselinePolicy, True),
    "optimized = two-clock + reuse": (lambda: TwoClockPolicy(), True),
    "two-clock, no reuse": (lambda: TwoClockPolicy(), False),
    "two-clock, no seniority": (lambda: TwoClockPolicy(seniority=False), True),
    "two-clock, no slot clock": (lambda: TwoClockPolicy(slot_freeing=False), True),
    "two-clock, 2 chunks budget": (lambda: TwoClockPolicy(chunk_allowance=2.0), True),
}


def evaluate(variants, traces, cost):
    """traces: list of (family, fixture). Returns {variant: (burst_pts, pressure_pts, notes)}."""
    results = {}
    base = {i: run_sim(fx, BaselinePolicy, False, cost, fam) for i, (fam, fx) in enumerate(traces)}
    for name, (pf, reuse) in variants.items():
        pts = {"burst": [], "pressure": []}
        fails = []
        for i, (fam, fx) in enumerate(traces):
            s = run_sim(fx, pf, reuse, cost, fam)
            p, why = trace_points([base[i]] * 3, [s] * 3, fam)   # sim is deterministic: 3 runs identical
            pts[fam].append(p)
            if why != "ok":
                fails.append(f"{fam}#{i}:{why}")
        results[name] = (statistics.mean(pts["burst"]), statistics.mean(pts["pressure"]), fails)
    return results, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode", type=float, default=25.0)
    ap.add_argument("--chunk-base", type=float, default=18.0)
    ap.add_argument("--chunk-per-tok", type=float, default=0.21)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--only-public", action="store_true")
    args = ap.parse_args()
    cost = CostModel(decode_base=args.decode, chunk_base=args.chunk_base, chunk_per_tok=args.chunk_per_tok)
    pb, pp = synthetic_public()
    public = [("burst", pb), ("pressure", pp)]
    print(f"cost model: decode {cost.decode(300):.1f} ms, 128-chunk {cost.chunk(128, 0):.1f} ms")
    print("\n== public practice pair (points per trace out of 20, raw metrics) ==")
    res, base = evaluate(VARIANTS, public, cost)
    for name, (pf, reuse) in VARIANTS.items():
        sb = run_sim(pb, pf, reuse, cost, "burst")
        sp = run_sim(pp, pf, reuse, cost, "pressure")
        b, p, fails = res[name]
        print(f"{name:36s} burst p95TTFT {sb['p95_ttft_ms']:7.0f} ms ({b:4.1f} pts) mk {sb['makespan_ms']:6.0f} | "
              f"pressure gap {sp['p95_worst_gap_ms']:5.0f} ms ({p:4.1f} pts) TTFT {sp['p95_ttft_ms']:6.0f} "
              f"mk {sp['makespan_ms']:6.0f} {' '.join(fails)}")
    if args.only_public:
        return
    traces = [("burst", random_burst(s)) for s in range(args.n)] + \
             [("pressure", random_pressure(s)) for s in range(args.n)]
    print(f"\n== {args.n} random burst + {args.n} random pressure traces in the official envelope ==")
    res, _ = evaluate(VARIANTS, traces, cost)
    for name, (b, p, fails) in res.items():
        print(f"{name:36s} burst {b:5.2f}/20  pressure {p:5.2f}/20  total {b + p:5.2f}/40  "
              f"guard/exact failures: {len(fails)} {' '.join(fails[:6])}")


if __name__ == "__main__":
    main()
