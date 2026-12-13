"""Live-check helper: run one trace with the optimized adapter and print the evidence judges ask for.

    python bench/live_check.py --inputs public-inputs.json             # a mini-trace cut from the public pair
    python bench/live_check.py --trace judges_trace.json --family pressure   # a trace file the judges give you

Prints: exactness vs the oracle, every request's scheduled arrival and commit timestamps, the key metrics,
and the scheduler's decisions with reasons (e.g. "gap clock: protected stream", "slot clock: ...").
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from bench.driver import WallClock, replay, warmup_fixture  # noqa: E402
from bench.metrics import summarize  # noqa: E402
from dotc.oracle import oracle_for_fixture  # noqa: E402
from submission import make_engine  # noqa: E402


def mini_traces(inputs):
    d = json.loads(Path(inputs).read_text())
    burst = [dict(r, arrival_ms=0) for r in d["burst"][:4]]                  # four short burst requests
    steady = [r for r in d["pressure"] if r.get("steady")][:4]
    longs = [r for r in d["pressure"] if not r.get("steady")][:2]          # two long prompts after the trigger
    return burst, steady + longs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="public-inputs.json")
    ap.add_argument("--trace")
    ap.add_argument("--family", choices=["burst", "pressure"])
    ap.add_argument("--show-decisions", type=int, default=40)
    a = ap.parse_args()
    from bench.run_practice import load_target
    model, eos = load_target("cuda")
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=eos, max_active=8)
    if a.trace:
        fx = json.loads(Path(a.trace).read_text())
        runs = [(a.family or ("pressure" if any(r.get("steady") for r in fx) else "burst"), fx)]
    else:
        b, p = mini_traces(a.inputs)
        runs = [("burst", b), ("pressure", p)]
    replay(warmup_fixture(), make_engine(ctx, "optimized"), WallClock())
    for fam, fx in runs:
        oracle = oracle_for_fixture(model, "cuda", fx)
        eng = make_engine(ctx, "optimized")
        eng.trace_on = True
        run = replay(fx, eng, WallClock())
        s = summarize(run, oracle, fam)
        print(f"\n===== {fam}: exact {s['exact_fraction']:.3f}  " +
              "  ".join(f"{k} {v:.1f}" for k, v in s.items() if k != "exact_fraction"))
        for rid in run["token_ids"]:
            c = run["commit_ms"][rid]
            print(f"  {rid:5s} arrival {run['scheduled_arrival_ms'][rid]:8.1f}  first {c[0]:8.1f}  "
                  f"TTFT {c[0] - run['scheduled_arrival_ms'][rid]:7.1f}  last {c[-1]:8.1f}  "
                  f"worst gap {max((y - x for x, y in zip(c, c[1:])), default=0):6.1f}  exact {run['token_ids'][rid] == oracle[rid]}")
        print("  counters:", dict(eng.counters))
        print(f"  first {a.show_decisions} decisions (time ms, step, event, request, reason):")
        for e in eng.trace[:a.show_decisions]:
            print("   ", e)


if __name__ == "__main__":
    main()
