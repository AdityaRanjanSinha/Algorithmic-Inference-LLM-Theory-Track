"""The one command that reproduces results/practice.json (run on a Colab T4).

    python bench/run_practice.py --out results/practice.json

(If public-inputs.json is missing it is created first, exactly as bench/prepare_inputs.py does.)

For each workload (burst, pressure) and each variant (baseline, optimized, ablation):
  warm up once with the brief's warmup requests, then run 3 timed replays, each with a fresh engine,
  resetting peak-memory stats before each replay. Also computes the oracle (each request alone) and
  reports exactness, the official metrics, engine counters and a decision trace of trial 1 of every variant.

Order: oracles, then the baseline on both workloads, and only then the CUDA graphs are built for the
optimized and ablation variants. Graph memory stays allocated once built (it is "compiled code"), so building
it first would add ~4-6 GB to the baseline's peak_allocated_mib although the baseline never uses it.

    python bench/run_practice.py --cpu-smoke       # tiny random model on CPU, to test the plumbing only
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from bench.driver import WallClock, replay, warmup_fixture  # noqa: E402
from bench.metrics import summarize  # noqa: E402
from dotc.oracle import oracle_for_fixture  # noqa: E402
from submission import make_engine  # noqa: E402

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
VARIANTS = ("baseline", "optimized", "ablation")


def load_target(device):
    from transformers import AutoTokenizer, Qwen2ForCausalLM
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16,
                                             attn_implementation="sdpa").to(device).eval()
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    return model, tok.eos_token_id


def one_replay(ctx, variant, fixture, trace=False):
    if ctx.device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    eng = make_engine(ctx, variant)
    eng.trace_on = trace
    run = replay(fixture, eng, WallClock())
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if ctx.device.startswith("cuda") else 0.0
    return run, eng, peak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", default="public-inputs.json")
    ap.add_argument("--out", default="results/practice.json")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--cpu-smoke", action="store_true")
    args = ap.parse_args()

    if args.cpu_smoke:
        from bench.traces import synthetic_public
        from tests.helpers import tiny_qwen
        model, eos, device = tiny_qwen(torch.float32, vocab=50000), 0, "cpu"
        burst, pressure = synthetic_public()
        for r in burst + pressure:      # keep the smoke test quick on CPU
            r["output_tokens"] = min(r["output_tokens"], 6)
    else:
        assert torch.cuda.is_available(), "run on a Colab T4 (Runtime > Change runtime type > T4 GPU)"
        device = "cuda"
        if not Path(args.inputs).exists():                  # one command: tokenise the public traces if needed
            from transformers import AutoTokenizer
            from bench.prepare_inputs import PUBLIC_DATA, prepare
            tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
            Path(args.inputs).write_text(json.dumps(prepare(json.loads(PUBLIC_DATA.read_text(encoding="utf-8")), tok),
                                                    indent=2) + "\n", encoding="utf-8")
            print("wrote", args.inputs, flush=True)
        model, eos = load_target(device)
        data = json.loads(Path(args.inputs).read_text())
        burst, pressure = data["burst"], data["pressure"]

    ctx = SimpleNamespace(target=model, device=device, eos_id=eos, max_active=8)
    env = dict(gpu=torch.cuda.get_device_name(0) if device == "cuda" else "cpu (smoke test)",
               torch=torch.__version__, transformers=__import__("transformers").__version__,
               target_revision=TARGET_REVISION)
    result = dict(environment=env, workloads={"burst": {}, "pressure": {}}, oracle={}, summary={"burst": {}, "pressure": {}},
                  counters={"burst": {}, "pressure": {}}, decision_trace={"burst": {}, "pressure": {}},
                  timing_samples={})
    families = (("burst", burst), ("pressure", pressure))
    for fam, fixture in families:
        t = time.time()
        result["oracle"][fam] = oracle_for_fixture(model, device, fixture)
        print(f"[{fam}] oracle computed in {time.time() - t:.1f}s", flush=True)

    for variant in VARIANTS:                     # baseline first: see the note at the top
        if variant != "baseline" and "cuda_graphs" not in env:
            probe = make_engine(ctx, "optimized")  # builds (and self-checks) the CUDA graphs once
            env["cuda_graphs"] = probe.ex.graph_status
            print("CUDA graphs:", env["cuda_graphs"], flush=True)
        for fam, fixture in families:
            oracle = result["oracle"][fam]
            replay(warmup_fixture(), make_engine(ctx, variant), WallClock())        # warmup, untimed
            trials, sums = [], []
            for i in range(args.trials):
                run, eng, peak = one_replay(ctx, variant, fixture, trace=(i == 0))
                trials.append(dict(peak_allocated_mib=round(peak, 1), token_ids=run["token_ids"],
                                   scheduled_arrival_ms=run["scheduled_arrival_ms"], commit_ms=run["commit_ms"]))
                s = summarize(run, oracle, fam)
                s["peak_allocated_mib"] = round(peak, 1)
                sums.append(s)
                if i == 0:
                    result["decision_trace"][fam][variant] = eng.trace
                    if variant == "optimized":
                        result["timing_samples"][fam] = eng.ex.timing_log
                result["counters"][fam].setdefault(variant, []).append(dict(eng.counters))
                print(f"[{fam}] {variant:9s} trial {i + 1}: " +
                      ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()),
                      flush=True)
            result["workloads"][fam][variant] = dict(trials=trials)
            med = {k: statistics.median(x[k] for x in sums) for k in sums[0]}
            med["min_exact_fraction"] = min(x["exact_fraction"] for x in sums)
            result["summary"][fam][variant] = med

    # timing calibration for the simulator / report
    allt = [x for v in result["timing_samples"].values() for x in v]
    dec = [x[3] for x in allt if x[0] == "decode"]
    chk = [x[3] for x in allt if x[0] == "chunk" and x[1] == 128]
    nf = [x[3] for x in allt if x[0] == "chunk_nf"]
    result["calibration"] = dict(decode_ms_median=statistics.median(dec) if dec else None,
                                 chunk128_ms_median=statistics.median(chk) if chk else None,
                                 chunk128_no_head_ms_median=statistics.median(nf) if nf else None)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print("\n=== medians over trials ===")
    for fam, by in result["summary"].items():
        for v, s in by.items():
            line = f"{fam:8s} {v:9s} exact(min) {s['min_exact_fraction']:.3f}  p95 TTFT {s['p95_ttft_ms']:8.1f} ms"
            if fam == "pressure":
                line += f"  p95 worst gap {s['p95_worst_gap_ms']:7.1f} ms"
            line += f"  makespan {s['makespan_ms']:8.1f} ms  peak {s['peak_allocated_mib']:.0f} MiB"
            print(line)
    print("calibration:", result["calibration"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
