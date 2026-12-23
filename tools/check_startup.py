"""T4 check (round 19): the official Qwen canary, and start-up time against the judge's limits.

The organisers (22 Dec) gave the limits: setup 300 s, engine initialisation 120 s, warmup 90 s (none of them part
of the measured latency); every private trace runs in a fresh worker process, so our graph build runs once per
trace. They also shared the official canary (tests/official-qwen-canary.json): a 16-token prompt and the 4 greedy
tokens a Colab T4 produced with the pinned model, torch 2.12.0+cu126, transformers 5.15.1, float16.

This prints:
  1. model load time (setup), versions next to the canary's;
  2. the first make_engine() call (our graph build and start-up checks), with the time after each stage;
  3. the brief's warmup replay with a fresh engine, and build + warmup together;
  4. the canary: the plain oracle and our engine (optimized) must both give the expected 4 tokens.

    python tools/check_startup.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    t0 = time.time()
    import torch
    import transformers
    from bench.driver import WallClock, replay, warmup_fixture
    from bench.run_practice import TARGET, TARGET_REVISION, load_target
    from dotc.oracle import oracle_tokens
    from submission import make_engine
    canary = json.loads((ROOT / "tests" / "official-qwen-canary.json").read_text())
    model, eos = load_target("cuda")
    t_load = time.time() - t0
    out = {}

    def say(s):
        print(s, flush=True)
        out.setdefault("log", []).append(s)

    say(f"1. setup (imports + model load): {t_load:.1f} s (limit 300). torch {torch.__version__}, transformers "
        f"{transformers.__version__}, GPU {torch.cuda.get_device_name(0)}; canary: torch {canary['torch']}, "
        f"transformers {canary['transformers']}, {canary['gpu']}; model {TARGET}@{TARGET_REVISION[:8]} vs "
        f"{canary['target']}@{canary['revision'][:8]}")
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=eos, max_active=8)
    t = time.time()
    eng = make_engine(ctx, "optimized")
    t_init = time.time() - t
    st = eng.ex.graph_status
    say(f"2. first make_engine (graph build + start-up checks): {t_init:.1f} s (limit 120). stages (s since start): "
        f"{st.get('build_s')}; partial lengths {st.get('partial_lengths')}, bdecode {st.get('bdecode')}, shadow "
        f"{st.get('shadow')}, shadow fill {st.get('prefill_shadow')} ({st.get('prefill_shadow_note')}), first-chunk "
        f"graph {st.get('first_graph')} ({st.get('first_graph_note')}), head rows {st.get('head_rows')} "
        f"({st.get('head_rows_note')}), keep-warm {st.get('keepwarm')} ({st.get('keepwarm_note')})")
    t = time.time()
    for v in ("optimized", "ablation"):
        replay(warmup_fixture(), make_engine(ctx, v), WallClock())
    t_warm = time.time() - t
    say(f"3. warmup replay (optimized + ablation, fresh engines): {t_warm:.1f} s (limit 90); build + warmup "
        f"{t_init + t_warm:.1f} s")
    req = dict(canary["request"])
    want = canary["expected_token_ids"]
    plain = oracle_tokens(model, "cuda", req["prompt_ids"], req["output_tokens"])
    got = replay([req], make_engine(ctx, "optimized"), WallClock())["token_ids"][req["request_id"]]
    ok = plain == want and got == want
    say(f"4. official canary: expected {want}, plain oracle {plain}, our engine {got} -> {'PASS' if ok else 'FAIL'}")
    margin = 120 - t_init
    say(f"VERDICT: canary {'PASS' if ok else 'FAIL'}; engine initialisation {t_init:.1f} s of 120 "
        f"({margin:.0f} s spare); build + warmup {t_init + t_warm:.1f} s")
    out.update(load_s=t_load, init_s=t_init, warm_s=t_warm, canary_ok=ok, plain=plain, engine=got,
               status={k: str(v) for k, v in st.items()})
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "startup_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
