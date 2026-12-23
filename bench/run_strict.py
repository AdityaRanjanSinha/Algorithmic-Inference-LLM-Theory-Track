"""Strict-trace rehearsal on the real GPU: the hand-built edge-of-envelope traces of bench/strict.py.

    python bench/run_strict.py                      # the quick set (about 10 minutes on a T4), 3 runs each
    python bench/run_strict.py --all --trials 1     # every strict trace, one run each (about 25 minutes)
    python bench/run_strict.py --only B2,P4
    python bench/run_strict.py --cpu-smoke          # tiny model on CPU, plumbing only

Same procedure and scoring as bench/run_random.py (oracle, then baseline and optimized, official per-trace formula
with the exactness gate and the 125% guards). It also prints the simulator's prediction for each trace (T4 cost
tables in bench/strict.py), so we see where the simulator is right or wrong. Peak GPU memory per trace is recorded
(the strict set includes the largest legal loads).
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
from bench.metrics import primary, trace_points  # noqa: E402
from bench.run_practice import load_target  # noqa: E402
from bench.run_random import describe, timed  # noqa: E402
from bench.strict import score as sim_score  # noqa: E402
from bench.strict import strict_traces  # noqa: E402
from dotc.oracle import oracle_for_fixture  # noqa: E402
from submission import make_engine  # noqa: E402

QUICK = ("B1", "B2", "B3", "B4", "B5", "B11", "B14", "B15", "P2", "P4", "P5", "P6", "P8", "P9", "P10", "P11")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="default results/strict_t4.json (--cpu-smoke: /tmp)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--ablation", action="store_true",
                    help="also run the ablation (baseline policy + our engine) and score it against the baseline")
    args = ap.parse_args()
    if args.out is None:
        args.out = "/tmp/smoke_strict_t4.json" if args.cpu_smoke else "results/strict_t4.json"
    T = strict_traces()
    names = [n for n in T if (args.all or n in QUICK)] if not args.only else args.only.split(",")
    if args.cpu_smoke:
        from tests.helpers import tiny_qwen
        model, eos, device = tiny_qwen(torch.float32, vocab=50000), 0, "cpu"
        names = names[:2] + [n for n in names if n.startswith("P")][:2]
    else:
        assert torch.cuda.is_available(), "run on a Colab T4 (Runtime > Change runtime type > T4 GPU)"
        device = "cuda"
        model, eos = load_target(device)
    ctx = SimpleNamespace(target=model, device=device, eos_id=eos, max_active=8)
    probe = make_engine(ctx, "optimized")
    print("CUDA graphs:", probe.ex.graph_status, flush=True)
    variants = ("baseline", "optimized") + (("ablation",) if args.ablation else ())
    for v in variants:
        replay(warmup_fixture(), make_engine(ctx, v), WallClock())
    out = dict(environment=dict(gpu=torch.cuda.get_device_name(0) if device == "cuda" else "cpu (smoke test)",
                                cuda_graphs=probe.ex.graph_status, trials=args.trials), traces=[])
    t_all = time.time()
    for k, name in enumerate(names):
        fam, fx, what = T[name]
        if args.cpu_smoke:
            for r in fx:
                r["output_tokens"] = min(r["output_tokens"], 5 if r.get("steady") else 3)   # steady: >= 4 (trigger)
                r["prompt_ids"] = r["prompt_ids"][:150] or [1]
            fx = fx[:6]
        t = time.time()
        oracle = oracle_for_fixture(model, device, fx)
        res, peak = {}, {}
        for v in variants:
            res[v], peak[v] = [], 0.0
            for _ in range(args.trials):
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                s = timed(ctx, v, fx, fam, oracle)
                for key in ("_decode_ms", "_chunk_ms", "_nf_ms"):
                    s.pop(key, None)
                res[v].append(s)
                if device == "cuda":
                    peak[v] = max(peak[v], torch.cuda.max_memory_allocated() / 2 ** 20)
        pts, why = trace_points(res["baseline"], res["optimized"], fam)
        key = primary(fam)
        B = statistics.median(s[key] for s in res["baseline"])
        T_ = statistics.median(s[key] for s in res["optimized"])
        exact = min(s["exact_fraction"] for v in res for s in res[v])
        sim = sim_score(fam, fx) if not args.cpu_smoke else {}
        row = dict(name=name, family=fam, what=what, shape=describe(fam, fx), points=round(pts, 2), status=why,
                   metric=key, baseline_ms=round(B, 1), optimized_ms=round(T_, 1), ratio=round(B / max(T_, 1e-3), 2),
                   min_exact=exact, peak_mib={v: round(p) for v, p in peak.items()},
                   sim_points=round(sim.get("points", 0.0), 2), sim_ratio=round(sim.get("ratio", 0.0), 2), runs=res)
        if args.ablation:
            pa, _ = trace_points(res["baseline"], res["ablation"], fam)
            A = statistics.median(s[key] for s in res["ablation"])
            row.update(ablation_points=round(pa, 2), ablation_ms=round(A, 1), ablation_ratio=round(B / max(A, 1e-3), 2))
        out["traces"].append(row)
        print(f"[{k + 1:2d}/{len(names)}] {name:4s} {fam:8s} {key} {B:8.1f} -> {T_:8.1f} ms ({row['ratio']:.2f}x) "
              f"= {pts:5.2f}/20 {why:14s} exact {exact:.3f}  sim {row['sim_points']:5.2f} ({row['sim_ratio']:.2f}x)  "
              f"peak {row['peak_mib']['optimized']} MiB  [{time.time() - t:.0f}s]  {what}", flush=True)
        if args.ablation:
            print(f"      ablation {row['ablation_ms']:8.1f} ms ({row['ablation_ratio']:.2f}x) = "
                  f"{row['ablation_points']:5.2f}/20  -> scheduler adds {pts - row['ablation_points']:+.2f}", flush=True)
        for s in res["optimized"]:
            a = s.get("worst_gap_audit")
            if a and pts < 19.95:
                print(f"      worst gap {a[0]} ms on {a[1]}: " + "; ".join(a[3][:12]))
                break
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\n=== summary ({time.time() - t_all:.0f}s) ===")
    for fam in ("burst", "pressure"):
        rows = [r for r in out["traces"] if r["family"] == fam]
        if rows:
            print(f"{fam:8s} mean {statistics.mean(r['points'] for r in rows):5.2f}/20 over {len(rows)} traces "
                  f"(simulator {statistics.mean(r['sim_points'] for r in rows):5.2f}); all exact: "
                  f"{all(r['min_exact'] == 1.0 for r in rows)}; max optimized peak "
                  f"{max(r['peak_mib']['optimized'] for r in rows)} MiB")
            if args.ablation:
                print(f"{'':8s} ablation {statistics.mean(r['ablation_points'] for r in rows):5.2f}/20")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
