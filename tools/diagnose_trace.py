"""T4 diagnosis (round 19): where does the time go in the weakest strict traces?

The T4 and the simulator disagree on B11 (a long request decoding, then one 16-token newcomer at 300 ms): the
simulator gives the newcomer a 55 ms first token and the trace 1.34x, the T4 measured 196-211 ms for the slowest
first token (1.14x). For each chosen trace this replays the optimized engine 3 times with the decision trace on and
prints, for the request with the slowest first token: its arrival, every scheduler decision and every timed GPU
operation (kind, tokens, context, ms, end time) between its arrival and its first token, and the same for the
simulator. Then it is clear which step the T4 spends the extra time in.

    python tools/diagnose_trace.py --only B11,B2,P4,B5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from bench.driver import WallClock, replay, warmup_fixture  # noqa: E402
from bench.strict import strict_traces, t4_costs  # noqa: E402
from dotc.engine import Engine  # noqa: E402
from dotc.policy import TwoClockPolicy  # noqa: E402
from dotc.sim import SimExecutor, VirtualClock  # noqa: E402


def ttfts(run):
    return {rid: run["commit_ms"][rid][0] - a for rid, a in run["scheduled_arrival_ms"].items() if run["commit_ms"][rid]}


def window(run, eng, rid, timing_log=None, pad=40.0):
    a = run["scheduled_arrival_ms"][rid]
    f = run["commit_ms"][rid][0]
    lines = [f"   slowest first token: {rid} arrival {a:.1f} first token {f:.1f} -> TTFT {f - a:.1f} ms"]
    ev = [e for e in eng.trace if a - pad <= e["t_ms"] <= f + 5]
    for e in ev[:80]:
        extra = {k: v for k, v in e.items() if k not in ("t_ms", "step", "ev", "rid")}
        lines.append(f"     {e['t_ms']:9.1f}  step {e['step']:4d}  {e['ev']:10s} {e['rid']:6s} {json.dumps(extra)[:120]}")
    if timing_log:
        for x in timing_log:
            if len(x) >= 5 and a - pad <= x[4] <= f + 5:
                lines.append(f"     {x[4]:9.1f}  gpu {x[0]:9s} tokens {x[1]:4d} ctx {x[2]:5d}  {x[3]:7.2f} ms")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="B11,B2,P4,B5")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--out", default="results/diagnose_trace_log.txt")
    args = ap.parse_args()
    from bench.run_practice import load_target
    from submission import make_engine
    T = strict_traces()
    model, eos = load_target("cuda")
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=eos, max_active=8)
    probe = make_engine(ctx, "optimized")
    print("CUDA graphs:", probe.ex.graph_status, flush=True)
    replay(warmup_fixture(), make_engine(ctx, "optimized"), WallClock())
    out = []

    def say(s):
        print(s, flush=True)
        out.append(s)

    for name in args.only.split(","):
        fam, fx, what = T[name]
        say(f"\n=== {name} ({fam}): {what}")
        cb, co = t4_costs()
        clock = VirtualClock()
        seng = Engine(SimExecutor(clock, co), TwoClockPolicy(), reuse=True, trace=True)
        srun = replay(fx, seng, clock)
        st = ttfts(srun)
        say("simulator TTFT ms: " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(st.items(), key=lambda kv: -kv[1])[:6]))
        worst_sim = max(st, key=st.get)
        for line in window(srun, seng, worst_sim):
            say(line)
        for k in range(args.trials):
            torch.cuda.synchronize()
            eng = make_engine(ctx, "optimized")
            eng.trace_on = True
            run = replay(fx, eng, WallClock())
            tt = ttfts(run)
            say(f"T4 run {k + 1} TTFT ms: " + ", ".join(f"{r} {v:.1f}" for r, v in sorted(tt.items(), key=lambda kv: -kv[1])[:6]))
            worst = max(tt, key=tt.get)
            if k == 0 or tt[worst] > 1.15 * st[worst_sim]:
                for line in window(run, eng, worst, eng.ex.timing_log):
                    say(line)
            if fam == "pressure":
                from bench.metrics import worst_gap_contents
                a = worst_gap_contents(run["steady"], eng.trace)
                if a:
                    say(f"   worst gap {a[0]} ms on {a[1]}: " + "; ".join(a[3][:14]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(out) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
