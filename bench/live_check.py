"""Live-check helper: run one trace with the optimized adapter and print the evidence the judges ask for.

From a shell (loads the model each time, ~1-2 min before the run starts):
    python bench/live_check.py                                   # mini-trace cut from the public pair
    python bench/live_check.py --trace judges_trace.json         # a trace file the judges give you

From the Colab notebook (load once, then each run takes seconds; this is what to use in the 5 minutes):
    from bench.live_check import LiveSession
    live = LiveSession()            # loads Qwen, builds and self-checks the CUDA graphs, warms up
    live.run()                      # the mini-trace: 4 short burst requests; 4 steady streams + 2 long prompts
    live.run("judges_trace.json")   # their file

Trace files can be: a list of requests ({request_id, arrival_ms, prompt_ids, output_tokens[, steady]}), a dict
with "burst" and/or "pressure" lists of such requests (like public-inputs.json), or the organisers' raw manifest
format (like bench/public-workloads.json, with "common"/"records" text), which is tokenised first.

Prints for each workload: exactness vs the oracle (each request alone), every request's scheduled arrival, first
commit, TTFT, worst gap and all commit timestamps, the engine counters, and on Pressure the scheduler decisions
inside the worst steady-stream gap (what ran between those two tokens and why), which is the "one timestamp that
shows an inference decision" for the code walkthrough.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from bench.driver import WallClock, replay, warmup_fixture  # noqa: E402
from bench.metrics import summarize  # noqa: E402
from dotc.oracle import oracle_for_fixture  # noqa: E402
from submission import make_engine  # noqa: E402


def mini_traces(inputs):
    """Fixed public-derived mini-trace: four short burst requests; four steady streams then two long prompts."""
    d = json.loads(Path(inputs).read_text())
    short = sorted(d["burst"], key=lambda r: (len(r["prompt_ids"]), r["request_id"]))[:4]
    burst = [dict(r, arrival_ms=0) for r in short]
    steady = [r for r in d["pressure"] if r.get("steady")][:4]
    longs = sorted([r for r in d["pressure"] if not r.get("steady")], key=lambda r: -len(r["prompt_ids"]))[:2]
    return [("burst", burst), ("pressure", steady + longs)]


def load_trace(path, family=None):
    data = json.loads(Path(path).read_text())
    if isinstance(data, list):
        fam = family or ("pressure" if any(r.get("steady") for r in data) else "burst")
        return [(fam, data)]
    if "records" in data:                                   # organisers' raw manifest: tokenise like the kit
        from transformers import AutoTokenizer
        from bench.prepare_inputs import TARGET, TARGET_REVISION, prepare
        data = prepare(data, AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION))
    return [(f, data[f]) for f in ("burst", "pressure") if data.get(f)]


class LiveSession:
    def __init__(self, inputs="public-inputs.json"):
        from bench.run_practice import load_target
        t = time.time()
        self.inputs = inputs
        model, eos = load_target("cuda")
        self.model = model
        self.ctx = SimpleNamespace(target=model, device="cuda", eos_id=eos, max_active=8)
        eng = make_engine(self.ctx, "optimized")             # builds + self-checks the CUDA graphs once
        replay(warmup_fixture(), eng, WallClock())           # the brief's warmup
        print(f"ready in {time.time() - t:.0f} s; CUDA graphs: {eng.ex.graph_status}", flush=True)

    def run(self, trace=None, family=None, show_decisions=0):
        runs = load_trace(trace, family) if trace else mini_traces(self.inputs)
        for fam, fx in runs:
            oracle = oracle_for_fixture(self.model, "cuda", fx)
            replay(warmup_fixture(), make_engine(self.ctx, "optimized"), WallClock())
            eng = make_engine(self.ctx, "optimized")
            eng.trace_on = True
            run = replay(fx, eng, WallClock())
            report(fam, fx, run, oracle, eng, show_decisions)


def report(fam, fx, run, oracle, eng, show_decisions=0):
    s = summarize(run, oracle, fam)
    print(f"\n===== {fam}: {len(fx)} requests, exact {sum(run['token_ids'][r] == oracle[r] for r in oracle)}/"
          f"{len(oracle)}  " + "  ".join(f"{k} {v:.1f}" for k, v in s.items() if k != "exact_fraction"))
    steady = set(run.get("steady", []))
    for rid in run["token_ids"]:
        c = run["commit_ms"][rid]
        a = run["scheduled_arrival_ms"][rid]
        print(f"  {rid:5s}{'*' if rid in steady else ' '} arrival {a:8.1f}  first {c[0]:8.1f}  TTFT {c[0] - a:7.1f}  "
              f"last {c[-1]:8.1f}  worst gap {max((y - x for x, y in zip(c, c[1:])), default=0):6.1f}  "
              f"exact {run['token_ids'][rid] == oracle[rid]}")
    print("  (* = steady stream; times in ms from replay start)")
    print("  commit timestamps:")
    for rid in run["token_ids"]:
        print(f"    {rid}: " + " ".join(f"{t:.0f}" for t in run["commit_ms"][rid]))
    print("  counters:", dict(eng.counters))
    if fam == "pressure" and steady:
        explain_worst_gap(run, eng)
    if show_decisions:
        print(f"  first {show_decisions} decisions (engine time ms, step, event, request, reason):")
        for e in eng.trace[:show_decisions]:
            print("   ", e)


def explain_worst_gap(run, eng):
    """The decisions between the two commits that form the worst steady-stream gap (from the engine's trace)."""
    commits = {}
    for e in eng.trace:
        if e["ev"] == "commit":
            commits.setdefault(e["rid"], []).append(e["t_ms"])
    worst = max(((b - a, rid, i) for rid in run["steady"] for i, (a, b) in enumerate(zip(commits.get(rid, []),
                                                                                        commits.get(rid, [])[1:]))),
                default=None)
    if worst is None:
        return
    g, rid, i = worst
    a, b = commits[rid][i], commits[rid][i + 1]
    print(f"  worst steady gap {g:.1f} ms ({rid}, tokens {i + 1}->{i + 2}); what ran in between:")
    for e in eng.trace:
        if a <= e["t_ms"] <= b and e["ev"] in ("commit", "chunk", "prefix_hit", "admit"):
            extra = e.get("why") or (f"{e.get('n')} prompt tokens" if e["ev"] == "chunk" else "")
            print(f"    t={e['t_ms']:9.1f}  step {e['step']:4d}  {e['ev']:10s} {e['rid']:5s} {extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="public-inputs.json")
    ap.add_argument("--trace")
    ap.add_argument("--family", choices=["burst", "pressure"])
    ap.add_argument("--show-decisions", type=int, default=0)
    a = ap.parse_args()
    LiveSession(a.inputs).run(a.trace, a.family, a.show_decisions)


if __name__ == "__main__":
    main()
