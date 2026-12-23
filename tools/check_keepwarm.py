"""T4 check (round 26): does the engine's keep-warm (dotc/keepwarm.py) help sparse traces, and does it stay safe?

For a few sparse Burst traces (requests far enough apart that the GPU idles for a second or more), runs the
baseline 3 times, then the optimized engine 3 times with keep-warm ON and 3 times OFF, alternating ON/OFF so
both see the same conditions. Prints p95 TTFT, points against the baseline and exactness for each.
Then two safety checks:
  * after a replay ends with keep-warm on, how long a full GPU sync waits (the kernel's self-stop: <= 2 s);
  * after stop_all() (what every new engine does first), how long the same sync waits (should be ~0).

    python tools/check_keepwarm.py
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.driver import WallClock, replay, warmup_fixture  # noqa: E402
from bench.metrics import summarize, trace_points  # noqa: E402
from bench.run_practice import load_target  # noqa: E402
from bench.strict import strict_traces  # noqa: E402
from bench.traces import random_burst  # noqa: E402
from dotc import keepwarm  # noqa: E402
from dotc.oracle import oracle_for_fixture  # noqa: E402
from submission import make_engine  # noqa: E402


def sparse_fixtures(vocab):
    g = torch.Generator().manual_seed(26)

    def ids(n):
        return torch.randint(1, vocab, (n,), generator=g).tolist()

    def req(i, t, n, out):
        return dict(request_id=f"k{i}", arrival_ms=t, prompt_ids=ids(n), output_tokens=out)
    T = strict_traces()
    return {
        "seed404": random_burst(404),
        "B4": T["B4"][1], "B5": T["B5"][1],
        "S1 mixed, 1.5-2.5 s apart": [req(0, 0, 59, 4), req(1, 1500, 59, 4), req(2, 3500, 768, 4),
                                      req(3, 6000, 200, 4)],
        "S2 128-token every 1.2 s": [req(10 + i, 1200 * i, 128, 3) for i in range(6)],
    }


def run(ctx, variant, fx, oracle, warm):
    os.environ["DOTC_KEEPWARM"] = "1" if warm else "0"
    keepwarm.stop_all()
    torch.cuda.synchronize()
    eng = make_engine(ctx, variant)
    out = replay(fx, eng, WallClock())
    s = summarize(out, oracle, "burst")
    s["warm_starts"] = eng.ex.warm.starts if getattr(eng.ex, "warm", None) is not None else 0
    s["keepwarm_status"] = eng.ex.graph_status.get("keepwarm_note") if variant != "baseline" else None
    return s, eng


def main():
    model, eos = load_target("cuda")
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=eos, max_active=8)
    probe = make_engine(ctx, "optimized")
    print("keep-warm:", probe.ex.graph_status.get("keepwarm"), probe.ex.graph_status.get("keepwarm_note"), flush=True)
    for v in ("baseline", "optimized"):
        replay(warmup_fixture(), make_engine(ctx, v), WallClock())
    log, res = [], {}

    def say(s):
        print(s, flush=True)
        log.append(s)

    for name, fx in sparse_fixtures(model.config.vocab_size).items():
        oracle = oracle_for_fixture(model, "cuda", fx)
        base = [run(ctx, "baseline", fx, oracle, False)[0] for _ in range(3)]
        on, off = [], []
        for _ in range(3):
            on.append(run(ctx, "optimized", fx, oracle, True)[0])
            off.append(run(ctx, "optimized", fx, oracle, False)[0])
        B = statistics.median(s["p95_ttft_ms"] for s in base)
        row = dict(baseline_ms=round(B, 1), exact=min(s["exact_fraction"] for s in base + on + off))
        for tag, runs in (("on", on), ("off", off)):
            T = statistics.median(s["p95_ttft_ms"] for s in runs)
            pts, why = trace_points(base, runs, "burst")
            row[tag] = dict(ms=round(T, 1), ratio=round(B / T, 2), points=round(pts, 2), why=why,
                            starts=[s["warm_starts"] for s in runs])
        res[name] = row
        arr = [r["arrival_ms"] for r in fx]
        say(f"{name:28s} ({len(fx)} requests over {max(arr) - min(arr)} ms): baseline {B:7.1f} ms | keep-warm ON "
            f"{row['on']['ms']:7.1f} ms ({row['on']['ratio']:.2f}x) = {row['on']['points']:5.2f}/20 | OFF "
            f"{row['off']['ms']:7.1f} ms ({row['off']['ratio']:.2f}x) = {row['off']['points']:5.2f}/20 | "
            f"exact {row['exact']:.3f} | kernel starts per run {row['on']['starts']}")
    on_pts = [r["on"]["points"] for r in res.values()]
    off_pts = [r["off"]["points"] for r in res.values()]
    say(f"mean points: keep-warm ON {statistics.mean(on_pts):.2f}, OFF {statistics.mean(off_pts):.2f}; "
        f"all exact: {all(r['exact'] == 1.0 for r in res.values())}")

    # safety: a replay that ends with the kernel running, then a full sync with and without stop_all()
    fx = list(sparse_fixtures(model.config.vocab_size).values())[3]
    oracle = oracle_for_fixture(model, "cuda", fx)
    _, eng = run(ctx, "optimized", fx, oracle, True)
    t = time.perf_counter()
    torch.cuda.synchronize()
    left = (time.perf_counter() - t) * 1e3
    _, eng = run(ctx, "optimized", fx, oracle, True)
    keepwarm.stop_all()
    t = time.perf_counter()
    torch.cuda.synchronize()
    stopped = (time.perf_counter() - t) * 1e3
    say(f"safety: after the last step a full sync waited {left:.0f} ms (kernel stops itself after "
        f"{keepwarm.max_seconds():g} s); after stop_all() {stopped:.2f} ms")
    res["safety"] = dict(sync_after_replay_ms=round(left, 1), sync_after_stop_all_ms=round(stopped, 2))
    os.environ["DOTC_KEEPWARM"] = "1"
    Path("results").mkdir(exist_ok=True)
    Path("results/keepwarm_check.json").write_text(json.dumps(res, indent=1))
    Path("results/keepwarm_check_log.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
