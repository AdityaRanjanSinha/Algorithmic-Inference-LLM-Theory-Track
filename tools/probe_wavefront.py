"""T4 probe (round 21): wavefront prefill (dotc/wavefront.py) against the engine's chunk-by-chunk prefill.

A lone long prompt is where we lose the most latency points (strict B2/B4/B11: 1.29-1.47x, 13-15 of 20), and its
first token is 6 chunks of 128-row products, one after another, that leave most of the T4's 40 SMs idle. The
wavefront runs the chunks of one prompt together (chunk c on layer l while chunk c-1 is on layer l+1), each with
its own unchanged kernels. For P = 2, 3, 4, 6 chunks and S = 1 (one stream: the whole prompt as a single graph,
no overlap), 2 and P streams this prints:
  * exact: cache and last logits bit for bit against plain transformers in 128-token chunks;
  * time: the engine's prefill (graphs, chunk by chunk, last chunk with head) vs the wavefront graph (+ copying
    its keys/values into the cache), alternating, median of 7 after 2 warm-up rounds; the tokens must agree.

    python tools/probe_wavefront.py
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
    from dotc.model_ops import RealExecutor
    from dotc.wavefront import WavefrontPrefill, check_wavefront
    model, _ = load_target("cuda")
    t0 = time.time()
    ex = RealExecutor(model, "cuda", graphs=True)
    fused = bool(ex.seg128 is not None and ex.seg128.fused)
    log, rows = [], []

    def say(s):
        print(s, flush=True)
        log.append(s)

    say(f"engine build {time.time() - t0:.0f} s; fused {fused}; free GPU memory "
        f"{torch.cuda.mem_get_info()[0] / 2 ** 30:.1f} GiB")
    g = torch.Generator().manual_seed(9)
    V = model.config.vocab_size
    pool = torch.cuda.graph_pool_handle()

    def seq(ids):
        ex.timing_log.clear()
        torch.cuda.synchronize()
        t = time.perf_counter()
        cache, tok = None, None
        for s in range(0, len(ids), 128):
            cache, tok = ex.prefill(cache, ids[s:s + 128], final=s + 128 >= len(ids))
        tk = int(tok.item())
        ms = (time.perf_counter() - t) * 1e3
        ex.flush()
        return ms, tk

    def wave(wf, ids):
        torch.cuda.synchronize()
        t = time.perf_counter()
        cache, tok, _ = wf.run(ids)
        tk = int(tok.item())
        return (time.perf_counter() - t) * 1e3, tk

    for P in (2, 3, 4, 6):
        ids = torch.randint(1, V, (P * 128,), generator=g).tolist()
        for S in sorted({1, 2, P}):
            row = dict(P=P, S=S)
            try:
                t = time.time()
                wf = WavefrontPrefill(model, P, "cuda", True, fused=fused, streams=S, pool=pool)
                row["build_s"] = round(time.time() - t, 1)
                ok, why = check_wavefront(model, "cuda", wf)
                row["exact"], row["why"] = ok, why
                a, b, toks = [], [], set()
                for rnd in range(9):
                    ms1, t1 = seq(ids)
                    ms2, t2 = wave(wf, ids)
                    toks |= {t1, t2}
                    if rnd >= 2:
                        a.append(ms1)
                        b.append(ms2)
                row.update(seq_ms=round(statistics.median(a), 2), wave_ms=round(statistics.median(b), 2),
                           same_token=len(toks) == 1)
                row["speedup"] = round(row["seq_ms"] / row["wave_ms"], 3)
                say(f"P={P} chunks, S={S} streams: exact {ok} ({why}); chunk by chunk {row['seq_ms']:.1f} ms, "
                    f"wavefront {row['wave_ms']:.1f} ms -> {row['speedup']:.2f}x; same token {row['same_token']}; "
                    f"build {row['build_s']} s")
                del wf
            except Exception as e:
                row["error"] = repr(e)[:300]
                say(f"P={P}, S={S}: error {row['error']}")
            torch.cuda.empty_cache()
            rows.append(row)
    Path("results").mkdir(exist_ok=True)
    Path("results/wavefront_probe.json").write_text(json.dumps(rows, indent=1))
    Path("results/wavefront_probe_log.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
