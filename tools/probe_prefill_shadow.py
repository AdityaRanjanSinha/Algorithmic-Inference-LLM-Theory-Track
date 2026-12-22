"""T4 probe (round 19): prompt-chunk attention on the per-request float32 shadow, and the first-chunk overhead.
(Kept as the record of Colab step 26. Since round 20 the prefill_shadow flag means "prompt chunks fill the decode
shadow" and the chunk's attention is untouched: tools/probe_round20.py times that.)

Round 19's diagnosis (results/diagnose_trace_log.txt) showed two things about prompt chunks on the T4:
  * chunk time grows with the context (23.3 ms at 256 tokens -> 27.4 ms at 640): PyTorch's math attention converts
    the whole cached K and V to float32 and repeats them for every chunk, as it did for decodes before round 10;
  * the first chunk of every request is 3-5 ms slower than its second, although its attention is the smallest.
This builds the engine's graphs (with the new start-up check), then
  1. times a 768-token prompt chunk by chunk with the prefill shadow on and off, alternately (5 rounds);
  2. profiles a first chunk (fresh cache) and a second chunk: the GPU kernels and the CPU time of each.

    python tools/probe_prefill_shadow.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from bench.run_practice import load_target
    from dotc import shadow
    from dotc.model_ops import RealExecutor
    model, _ = load_target("cuda")
    t0 = time.time()
    ex = RealExecutor(model, "cuda", graphs=True)
    st = ex.graph_status
    log = []

    def say(s):
        print(s, flush=True)
        log.append(s)

    say(f"build {time.time() - t0:.0f} s; shadow {st.get('shadow')} ({st.get('shadow_note')}), prefill shadow "
        f"{st.get('prefill_shadow')} ({st.get('prefill_shadow_note')}), partial lengths {st.get('partial_lengths')}")
    segs = [ex.seg128, *ex.partial.values()]
    on0 = bool(st.get("prefill_shadow"))
    g = torch.Generator().manual_seed(3)
    prompt = torch.randint(1, model.config.vocab_size, (768,), generator=g).tolist()

    def one_prompt(flag, hint=True):
        for s in segs:
            s.prefill_shadow = flag
        ex.timing_log.clear()
        cache = None
        for s in range(0, 768, 128):
            cache, tok = ex.prefill(cache, prompt[s:s + 128], final=s + 128 == 768, cap_hint=832 if hint else 0)
        ex.to_host(tok)
        ex.flush()
        ms = [x[3] for x in ex.timing_log]
        shadow.release(cache)
        return ms, int(tok.item())

    res = {"on": [], "off": []}
    toks = set()
    if on0:
        for _ in range(2):
            one_prompt(True)
            one_prompt(False)
        for _ in range(5):
            for flag in (True, False):
                ms, tok = one_prompt(flag)
                res["on" if flag else "off"].append(ms)
                toks.add(tok)
        med = {k: [statistics.median(r[i] for r in v) for i in range(6)] for k, v in res.items()}
        for k in ("off", "on"):
            say(f"prefill shadow {k:3s}: chunk ms by context 128..768: " + ", ".join(f"{x:.2f}" for x in med[k])
                + f"  -> 768-token prompt {sum(med[k]):.1f} ms")
        say(f"saving {sum(med['off']) - sum(med['on']):.1f} ms per 768-token prompt; same first token both ways: "
            f"{len(toks) == 1}")
    else:
        say("prefill shadow is off after the start-up check, so no timing")

    # first-chunk overhead: profile a fresh-cache chunk and a second chunk
    from torch.profiler import ProfilerActivity, profile
    for s in segs:
        s.prefill_shadow = on0
    rows = {}
    for label, pre in (("first chunk (fresh cache)", 0), ("second chunk (context 256)", 1)):
        for _ in range(3):
            cache = None
            for s in range(0, 128 * pre, 128):
                cache, _ = ex.prefill(cache, prompt[s:s + 128], final=False, cap_hint=832)
            ex.flush()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                t = time.perf_counter()
                cache, tok = ex.prefill(cache, prompt[128 * pre:128 * pre + 128], final=False, cap_hint=832)
                torch.cuda.synchronize()
                wall = (time.perf_counter() - t) * 1e3
            shadow.release(cache)
        ka = prof.key_averages()
        gpu = sorted([(e.key, e.device_time_total / 1e3, e.count) for e in ka if e.device_time_total > 0],
                     key=lambda x: -x[1])
        cpu = sorted([(e.key, e.self_cpu_time_total / 1e3, e.count) for e in ka], key=lambda x: -x[1])
        rows[label] = dict(wall_ms=round(wall, 2), gpu_ms=round(sum(x[1] for x in gpu), 2),
                           gpu_top=[(k[:70], round(t, 3), c) for k, t, c in gpu[:12]],
                           cpu_top=[(k[:70], round(t, 3), c) for k, t, c in cpu[:12]])
        say(f"{label}: wall {wall:.2f} ms, GPU kernels {rows[label]['gpu_ms']:.2f} ms")
        say("   GPU: " + "; ".join(f"{k} {t:.2f} ms x{c}" for k, t, c in rows[label]["gpu_top"][:8]))
        say("   CPU: " + "; ".join(f"{k} {t:.2f} ms x{c}" for k, t, c in rows[label]["cpu_top"][:8]))
    Path("results").mkdir(exist_ok=True)
    Path("results/prefill_shadow_probe.json").write_text(json.dumps(dict(status={k: str(v) for k, v in st.items()},
                                                                         ab=res, profile=rows), indent=1))
    Path("results/prefill_shadow_probe_log.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
