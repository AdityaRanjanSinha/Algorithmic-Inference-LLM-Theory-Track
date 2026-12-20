"""Strict traces: hand-built workloads at the edges of the official envelope, where a 2x win is hardest.

The random rehearsal (bench/run_random.py) draws traces from a broad generator. Most of them are crowded,
and a crowded trace is where scheduling wins big. The private suite may hold quieter or harsher shapes:
a single request, requests that never overlap, 24 long prompts at once, near-matching prompts, many
newcomers next to the steady streams. This file names such traces, all inside the envelope:

  * 1-24 requests (Pressure: 5-24 including the 4 steady streams), prompts 1-768, outputs 1-64
    (steady streams 12-64), integer release offsets 0-5000 ms, at least one delayed request at offset 0.

    python -m bench.strict                 # simulator, with the T4 costs measured on 20 Dec (round 10)
    python -m bench.strict --only P1,B4    # a subset

The simulator uses two cost tables, one per engine, taken from T4 logs (results/graph_check_log.txt,
results/partial_chunk_probe_log.txt, results/random_t4.json calibration). bench/run_strict.py runs the
same traces on the real T4.
"""
from __future__ import annotations

import argparse
import bisect
import random
import statistics

from bench.driver import replay
from bench.metrics import summarize, trace_points
from dotc.engine import Engine
from dotc.policy import BaselinePolicy, TwoClockPolicy
from dotc.sim import CostModel, SimExecutor, VirtualClock, sim_oracle

VOCAB = 50000


# ----------------------------------------------------------------------------------------------- traces
def _ids(rng, n):
    return [rng.randrange(1, VOCAB) for _ in range(n)]


def _req(i, t, p, out, steady=None, prefix="r"):
    d = dict(request_id=f"{prefix}{i}", arrival_ms=int(t), prompt_ids=list(p), output_tokens=int(out))
    if steady is not None:
        d["steady"] = steady
    return d


def _burst(rows):
    """rows: (arrival_ms, prompt_ids, output_tokens). Sorted by arrival (stable: fixture order breaks ties)."""
    rows = sorted(rows, key=lambda r: r[0])
    return [_req(i, t, p, o) for i, (t, p, o) in enumerate(rows)]


def _pressure(steady, delayed):
    """steady: 4 x (prompt, out). delayed: (offset_ms, prompt, out); at least one offset 0."""
    assert len(steady) == 4 and any(o == 0 for o, _, _ in delayed)
    fx = [_req(i, 0, p, o, True, "s") for i, (p, o) in enumerate(steady)]
    fx += [_req(i, t, p, o, False, "d") for i, (t, p, o) in enumerate(sorted(delayed, key=lambda r: r[0]))]
    return fx


def strict_traces(seed=7):
    """{name: (family, fixture, what it stresses)}"""
    rng = random.Random(seed)
    T = {}

    # ---------------------------------------------------------------- Burst
    T["B1"] = ("burst", _burst([(0, _ids(rng, 1), 1)]), "one request, one-token prompt, one output")
    T["B2"] = ("burst", _burst([(0, _ids(rng, 768), 64)]), "one request, 768-token prompt (6 chunks)")
    T["B3"] = ("burst", _burst([(0, _ids(rng, 129), 8)]), "one request, 129 tokens (1 full + 1-token chunk)")
    T["B4"] = ("burst", _burst([(i * 700, _ids(rng, 768), 1) for i in range(7)]),
               "7 isolated 768-token requests, 700 ms apart, 1 output: no overlap, pure prefill speed")
    T["B5"] = ("burst", _burst([(i * 400, _ids(rng, rng.choice([33, 100, 200, 300])), 2) for i in range(12)]),
               "12 isolated short requests, 400 ms apart: per-request fixed cost")
    T["B6"] = ("burst", _burst([(0, _ids(rng, 768), 64) for _ in range(24)]),
               "24 x 768 tokens at once, 64 outputs: 16 queued behind 8 slots")
    T["B7"] = ("burst", _burst([(0, _ids(rng, 1), 64) for _ in range(24)]),
               "24 one-token prompts at once, 64 outputs: decode-bound")
    same = _ids(rng, 768)
    T["B8"] = ("burst", _burst([(0, same, 64) for _ in range(24)]), "24 identical 768-token prompts at once")
    base = _ids(rng, 700)
    T["B9"] = ("burst", _burst([(0, base + _ids(rng, rng.randint(1, 68)), 32) for _ in range(16)]),
               "16 near-matches: same 700-token prefix, different non-aligned tails")
    T["B10"] = ("burst", _burst([(i * 200, _ids(rng, rng.choice([64, 256, 512, 768])), 64) for i in range(24)]),
                "24 requests every 200 ms, 64 outputs: newcomers keep landing among running streams")
    T["B11"] = ("burst", _burst([(0, _ids(rng, 768), 64)] + [(300, _ids(rng, 16), 4)]),
                "a long request decoding, then one short newcomer")
    T["B12"] = ("burst", _burst([(0, _ids(rng, 768), 64) for _ in range(9)]),
                "9 long requests at once: the 9th waits for a slot and is the p95")
    T["B13"] = ("burst", _burst([(w * 2500, _ids(rng, rng.randint(1, 768)), rng.randint(1, 64))
                                 for w in range(3) for _ in range(8)]),
                "three waves of 8 at 0, 2500, 5000 ms")
    T["B14"] = ("burst", _burst([(0, _ids(rng, 127), 64)] + [(t, _ids(rng, 127), 64) for t in (5, 10, 15)]),
                "4 non-aligned 127-token prompts, 5 ms apart")
    T["B15"] = ("burst", _burst([(0, _ids(rng, 768), 64)] + [(t, _ids(rng, 1), 1) for t in (50, 100, 150)]),
                "one long prompt, then one-token prompts that each want 1 token")

    # ---------------------------------------------------------------- Pressure
    def st(n, out):
        return [(_ids(rng, n), out) for _ in range(4)]

    T["P1"] = ("pressure", _pressure(st(768, 64), [(0, _ids(rng, 768), 64) for _ in range(20)]),
               "4 steady x 768 + 20 delayed x 768 at offset 0 (maximum load)")
    T["P2"] = ("pressure", _pressure(st(1, 12), [(0, _ids(rng, 768), 16)]),
               "4 steady one-token prompts, 12 outputs, one long newcomer")
    T["P3"] = ("pressure", _pressure(st(128, 64), [(0, _ids(rng, rng.randint(1, 16)), 64) for _ in range(20)]),
               "20 short newcomers at once: they become streams next to the steady ones")
    T["P4"] = ("pressure", _pressure(st(768, 12), [(0, _ids(rng, 768), 16)]),
               "4 steady x 768 with only 12 outputs: start-up gap dominates")
    T["P5"] = ("pressure", _pressure(st(512, 64), [(t, _ids(rng, 768), 1) for t in (0, 1000, 2000, 3000)]),
               "isolated long newcomers, one output each")
    T["P6"] = ("pressure", _pressure([(same[:512], 48)] * 4, [(0, same, 16), (40, same, 16), (100, same, 16)]),
               "identical steady prompts, newcomers share their prefix")
    T["P7"] = ("pressure", _pressure(st(200, 64), [(rng.randint(0, 5000) if i else 0, _ids(rng, rng.randint(1, 768)),
                                                    rng.randint(1, 64)) for i in range(20)]),
               "20 newcomers spread over 5 s")
    T["P8"] = ("pressure", _pressure([(_ids(rng, n), o) for n, o in ((1, 64), (768, 64), (300, 40), (50, 12))],
                                     [(0, _ids(rng, 768), 16), (0, _ids(rng, 768), 16)]),
               "steady streams of very different lengths")
    T["P9"] = ("pressure", _pressure(st(768, 64), [(0, _ids(rng, 768), 16) for _ in range(8)]),
               "4 steady x 768 + 8 long newcomers at offset 0")
    T["P10"] = ("pressure", _pressure(st(128, 48), [(o, _ids(rng, 768), 16) for o in (0, 0, 40, 40, 100, 100, 160, 160)]),
                "the public shape (sanity check)")
    T["P11"] = ("pressure", _pressure(st(16, 64), [(0, _ids(rng, 1), 1)]),
                "minimal: one one-token newcomer; steady rounds alone")
    T["P12"] = ("pressure", _pressure(st(128, 64), [(o, _ids(rng, 129), 64) for o in range(0, 4000, 200)]),
                "a 129-token newcomer every 200 ms, all streaming 64 tokens")
    return T


# ------------------------------------------------------------------------------------------ T4 cost tables
class TableCost(CostModel):
    """Piecewise-linear chunk cost in the chunk length, linear decode cost in the context length."""

    def __init__(self, decode0, decode_per_ctx, chunk_table, inner_saving_ms, chunk_per_tok_ctx=0.00004,
                 step_overhead=0.3):
        super().__init__(decode_base=decode0, decode_per_ctx=decode_per_ctx, chunk_per_tok_ctx=chunk_per_tok_ctx,
                         step_overhead=step_overhead, head_skip_per_tok=inner_saving_ms / 128)
        self.xs = [x for x, _ in chunk_table]
        self.ys = [y for _, y in chunk_table]

    def chunk(self, n, ctx):
        i = bisect.bisect_left(self.xs, n)
        if i == 0:
            base = self.ys[0]
        elif i >= len(self.xs):
            base = self.ys[-1]
        else:
            x0, x1, y0, y1 = self.xs[i - 1], self.xs[i], self.ys[i - 1], self.ys[i]
            base = y0 + (y1 - y0) * (n - x0) / (x1 - x0)
        return base + self.chunk_per_tok_ctx * n * ctx


def t4_costs():
    """(baseline, optimized) cost tables, from the round-10 T4 logs."""
    baseline = TableCost(33.3, 0.005, [(1, 35.9), (7, 34.6), (33, 35.4), (64, 34.4), (100, 44.4), (127, 45.7),
                                        (128, 36.0)], inner_saving_ms=0.0)
    optimized = TableCost(16.8, 0.0017, [(1, 17.5), (7, 17.9), (33, 22.5), (64, 24.3), (100, 27.0), (127, 28.6),
                                          (128, 29.5)], inner_saving_ms=3.4)
    return baseline, optimized


# ---------------------------------------------------------------------------------------------- scoring
def sim_run(fx, policy, reuse, cost, fam):
    clock = VirtualClock()
    eng = Engine(SimExecutor(clock, cost), policy, reuse=reuse)
    run = replay(fx, eng, clock)
    oracle = {r["request_id"]: sim_oracle(r["prompt_ids"], r["output_tokens"]) for r in fx}
    s = summarize(run, oracle, fam)
    s["counters"] = dict(eng.counters)
    return s


def score(fam, fx, costs=None, policy_factory=TwoClockPolicy):
    cb, co = costs or t4_costs()
    b = sim_run(fx, BaselinePolicy(), False, cb, fam)
    o = sim_run(fx, policy_factory(), True, co, fam)
    pts, why = trace_points([b] * 3, [o] * 3, fam)
    key = "p95_ttft_ms" if fam == "burst" else "p95_worst_gap_ms"
    return dict(points=pts, why=why, B=b[key], T=o[key], ratio=b[key] / max(o[key], 1e-3),
                mk=(b["makespan_ms"], o["makespan_ms"]), ttft=(b["p95_ttft_ms"], o["p95_ttft_ms"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    T = strict_traces()
    names = [n for n in T if not args.only or n in args.only.split(",")]
    print(f"{'trace':5s} {'points':>6s} {'ratio':>6s} {'base ms':>9s} {'ours ms':>9s}  guard   description")
    per = {"burst": [], "pressure": []}
    for n in names:
        fam, fx, what = T[n]
        r = score(fam, fx)
        per[fam].append(r["points"])
        print(f"{n:5s} {r['points']:6.2f} {r['ratio']:5.2f}x {r['B']:9.1f} {r['T']:9.1f}  {r['why']:7s} {what}")
    for fam, v in per.items():
        if v:
            print(f"{fam}: mean {statistics.mean(v):.2f}/20 over {len(v)} traces, below 20: {sum(p < 19.95 for p in v)}")


if __name__ == "__main__":
    main()
