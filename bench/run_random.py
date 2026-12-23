"""Hidden-trace rehearsal on the real GPU: random Burst and Pressure traces inside the official envelope.

    python bench/run_random.py --out results/random_t4.json          # 10 burst + 10 pressure, 3 runs each
    python bench/run_random.py --cpu-smoke                            # tiny model on CPU, plumbing only

For every trace: the oracle (each request alone), then baseline and optimized, 3 fresh replays each
(after one untimed warmup per variant), scored with the official per-trace formula
20 * min(1, B / 2T) with the exactness gate and the 125% guards. The traces come from the same
generator as the simulator, but with seeds the scheduler was never tuned on (100+), so this is a
held-out test. Token ids are random, which is a harder exactness test than English text.

Also re-scores each trace on the simulator with the costs measured in this run, so the printout
shows how well the simulator predicts the GPU.

Results are written after every trace, so an interrupted Colab run keeps what it finished.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from bench.driver import WallClock, replay, warmup_fixture  # noqa: E402
from bench.metrics import primary, summarize, trace_points, worst_gap_contents  # noqa: E402
from bench.run_practice import load_target  # noqa: E402
from bench.traces import random_burst, random_pressure  # noqa: E402
from dotc.engine import Engine  # noqa: E402
from dotc.oracle import oracle_for_fixture  # noqa: E402
from dotc.policy import BaselinePolicy, TwoClockPolicy  # noqa: E402
from dotc.sim import CostModel, SimExecutor, VirtualClock, sim_oracle  # noqa: E402
from dotc import keepwarm as _keepwarm  # noqa: E402
from submission import make_engine  # noqa: E402


def describe(fam, fx):
    """Shape of a trace, to see which kinds fall short of 2x."""
    prompts = [tuple(r["prompt_ids"]) for r in fx]
    arr = [r["arrival_ms"] for r in fx]
    d = dict(n=len(fx), spread_ms=max(arr) - min(arr),
             mean_prompt=round(statistics.mean(len(p) for p in prompts)),
             mean_out=round(statistics.mean(r["output_tokens"] for r in fx), 1),
             repeated_prompts=len(prompts) - len(set(prompts)))
    if fam == "pressure":
        st = [r for r in fx if r.get("steady")]
        d["steady_prompt"] = len(st[0]["prompt_ids"])
        d["steady_out"] = [r["output_tokens"] for r in st]
        d["newcomers"] = len(fx) - len(st)
    return d


def timed(ctx, variant, fx, fam, oracle):
    if ctx.device.startswith("cuda"):
        _keepwarm.stop_all()                 # an earlier engine's idle kernel would hold up the sync
        torch.cuda.synchronize()
    eng = make_engine(ctx, variant)
    eng.trace_on = fam == "pressure" and variant == "optimized"     # for the worst-gap audit
    run = replay(fx, eng, WallClock())
    s = summarize(run, oracle, fam)
    if eng.trace_on:
        s["worst_gap_audit"] = worst_gap_contents(run["steady"], eng.trace)
    tl = eng.ex.timing_log
    s["_decode_ms"] = [x[3] for x in tl if x[0] == "decode"]
    s["_chunk_ms"] = [x[3] for x in tl if x[0] == "chunk" and x[1] == 128]
    s["_nf_ms"] = [x[3] for x in tl if x[0] == "chunk_nf"]
    return s


def sim_points(fam, fx, cost_base, cost_opt):
    def run(pol, reuse, cost):
        clock = VirtualClock()
        eng = Engine(SimExecutor(clock, cost), pol, reuse=reuse)
        r = replay(fx, eng, clock)
        orc = {q["request_id"]: sim_oracle(q["prompt_ids"], q["output_tokens"]) for q in fx}
        return summarize(r, orc, fam)
    b = run(BaselinePolicy(), False, cost_base)
    o = run(TwoClockPolicy(), True, cost_opt)
    return trace_points([b] * 3, [o] * 3, fam)[0]


def cost_from(samples_dec, samples_chunk, samples_nf=()):
    dec = statistics.median(samples_dec) if samples_dec else 25.0
    chk = statistics.median(samples_chunk) if samples_chunk else 45.0
    skip = max(0.0, chk - statistics.median(samples_nf)) / 128 if samples_nf else 0.0
    return CostModel(decode_base=dec, chunk_base=chk - 0.21 * 128, chunk_per_tok=0.21, head_skip_per_tok=skip)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="default results/random_t4.json (a --cpu-smoke run writes to /tmp instead)")
    ap.add_argument("--n", type=int, default=10, help="traces per family")
    ap.add_argument("--seed0", type=int, default=100, help="first seed (the tuner used 0-59)")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--cpu-smoke", action="store_true")
    args = ap.parse_args()
    if args.out is None:                    # a CPU smoke test must never overwrite the real T4 results
        args.out = "/tmp/smoke_random_t4.json" if args.cpu_smoke else "results/random_t4.json"

    if args.cpu_smoke:
        from tests.helpers import tiny_qwen
        model, eos, device = tiny_qwen(torch.float32, vocab=50000), 0, "cpu"
    else:
        assert torch.cuda.is_available(), "run on a Colab T4 (Runtime > Change runtime type > T4 GPU)"
        device = "cuda"
        model, eos = load_target(device)
    ctx = SimpleNamespace(target=model, device=device, eos_id=eos, max_active=8)
    probe = make_engine(ctx, "optimized")
    print("CUDA graphs:", probe.ex.graph_status, flush=True)
    for v in ("baseline", "optimized"):
        replay(warmup_fixture(), make_engine(ctx, v), WallClock())

    traces = [("burst", args.seed0 + i, random_burst(args.seed0 + i)) for i in range(args.n)] + \
             [("pressure", args.seed0 + i, random_pressure(args.seed0 + i)) for i in range(args.n)]
    if args.cpu_smoke:
        traces = traces[:2] + traces[args.n:args.n + 2]
        for _, _, fx in traces:
            for r in fx:
                r["output_tokens"] = min(r["output_tokens"], 4)
                r["prompt_ids"] = r["prompt_ids"][:200] or [1]

    out = dict(environment=dict(gpu=torch.cuda.get_device_name(0) if device == "cuda" else "cpu (smoke test)",
                                cuda_graphs=probe.ex.graph_status, seeds_from=args.seed0, trials=args.trials),
               traces=[])
    samples = {"baseline": ([], [], []), "optimized": ([], [], [])}
    t_all = time.time()
    for k, (fam, seed, fx) in enumerate(traces):
        t = time.time()
        oracle = oracle_for_fixture(model, device, fx)
        res = {}
        for v in ("baseline", "optimized"):
            res[v] = [timed(ctx, v, fx, fam, oracle) for _ in range(args.trials)]
            for s in res[v]:
                samples[v][0].extend(s.pop("_decode_ms"))
                samples[v][1].extend(s.pop("_chunk_ms"))
                samples[v][2].extend(s.pop("_nf_ms"))
        pts, why = trace_points(res["baseline"], res["optimized"], fam)
        key = primary(fam)
        B = statistics.median(s[key] for s in res["baseline"])
        T = statistics.median(s[key] for s in res["optimized"])
        exact = min(s["exact_fraction"] for v in res for s in res[v])
        row = dict(family=fam, seed=seed, shape=describe(fam, fx), points=round(pts, 2), status=why,
                   metric=key, baseline_ms=round(B, 1), optimized_ms=round(T, 1),
                   ratio=round(B / max(T, 1e-3), 2), min_exact=exact, runs=res)
        out["traces"].append(row)
        print(f"[{k + 1:2d}/{len(traces)}] {fam:8s} seed {seed}: {key} {B:8.1f} -> {T:8.1f} ms "
              f"({row['ratio']:.2f}x) = {pts:5.2f}/20 {why:14s} exact {exact:.3f}  "
              f"{row['shape']}  [{time.time() - t:.0f}s]", flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1))

    # simulator re-score with the costs this GPU just showed, one cost model per variant
    cb, co = cost_from(*samples["baseline"]), cost_from(*samples["optimized"])
    out["calibration"] = {v: dict(decode_ms_median=statistics.median(d) if d else None,
                                  chunk128_ms_median=statistics.median(c) if c else None,
                                  chunk128_no_head_ms_median=statistics.median(nf) if nf else None)
                          for v, (d, c, nf) in samples.items()}
    for row, (fam, _, fx) in zip(out["traces"], traces):
        row["sim_points"] = round(sim_points(fam, fx, cb, co), 2)
    Path(args.out).write_text(json.dumps(out, indent=1))

    print(f"\n=== summary ({time.time() - t_all:.0f}s) ===")
    print("calibration:", out["calibration"])
    for fam in ("burst", "pressure"):
        rows = [r for r in out["traces"] if r["family"] == fam]
        if not rows:
            continue
        gpu = statistics.mean(r["points"] for r in rows)
        sim = statistics.mean(r["sim_points"] for r in rows)
        short = [r for r in rows if r["points"] < 19.95]
        print(f"{fam:8s} GPU mean {gpu:5.2f}/20   simulator {sim:5.2f}/20   "
              f"full marks {len(rows) - len(short)}/{len(rows)}   all exact: {all(r['min_exact'] == 1.0 for r in rows)}")
        for r in sorted(short, key=lambda r: r["points"]):
            print(f"   short: seed {r['seed']} {r['points']:5.2f} pts ({r['ratio']:.2f}x, {r['status']}) {r['shape']}")
            for s in r["runs"].get("optimized", []):
                a = s.get("worst_gap_audit")
                if a:
                    print(f"      worst gap {a[0]} ms on {a[1]}: " + "; ".join(a[3]))
    tot = sum(statistics.mean(r["points"] for r in out["traces"] if r["family"] == f)
              for f in ("burst", "pressure") if any(r["family"] == f for r in out["traces"]))
    print(f"latency points, mean over these traces: {tot:.2f}/40")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
