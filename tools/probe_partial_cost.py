"""T4 probe (round 22): why a short last chunk costs almost as much as a full one.

Partial-chunk graphs on the T4 (results/partial_chunk_probe_log.txt): 7 tokens 18.9 ms, 33 tokens 24.0, 64 tokens 26.1,
128 tokens 33.0. Round 17 found that cuBLAS changes its adding order with the row count: one chain up to 16 rows,
then for 17-64 rows long sums cut into many slices (q/o 96, down 280, gate/head 48), and again 2-5 slices from 65.
If those many slices cost real time (partial sums written to memory and added by a separate kernel), an exact
kernel that keeps cuBLAS's adding order but holds the slices in registers could make 17-64-token last chunks much
cheaper: that decides whether to try. This prints:
  1. each product shape alone (q, k, v, o, gate, up, down, head) at 1, 8, 16, 17, 33, 44, 64, 65, 100, 128 rows:
     time per call (CUDA events, 50 calls) and the kernels cuBLAS launches (names, so a split-K reduce shows up);
  2. the engine's partial-chunk graph (after a 128-token prefix, output head included) at the same lengths.

    python tools/probe_partial_cost.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROWS = (1, 8, 16, 17, 33, 44, 64, 65, 100, 128)


def main():
    from torch.profiler import ProfilerActivity, profile
    from bench.run_practice import load_target
    from dotc.model_ops import RealExecutor
    model, _ = load_target("cuda")
    log, res = [], {"shapes": {}, "chunks": {}}

    def say(s):
        print(s, flush=True)
        log.append(s)

    lay = model.model.layers[3]
    lins = dict(q=lay.self_attn.q_proj, k=lay.self_attn.k_proj, v=lay.self_attn.v_proj, o=lay.self_attn.o_proj,
                gate=lay.mlp.gate_proj, up=lay.mlp.up_proj, down=lay.mlp.down_proj, head=model.lm_head)
    g = torch.Generator(device="cuda").manual_seed(1)
    with torch.inference_mode():
        for name, lin in lins.items():
            K = lin.in_features
            row = {}
            for M in ROWS:
                x = torch.randn(1, M, K, device="cuda", dtype=torch.float16, generator=g) * 0.5
                for _ in range(3):
                    lin(x)
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(50):
                    lin(x)
                e1.record()
                torch.cuda.synchronize()
                ms = e0.elapsed_time(e1) / 50
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    lin(x)
                    torch.cuda.synchronize()
                ks = [(e.key[:60], round(e.device_time_total / 1e3, 4)) for e in prof.key_averages()
                      if e.device_time_total > 0 and not e.key.startswith("aten")]
                row[M] = dict(ms=round(ms, 4), kernels=ks)
            res["shapes"][name] = row
            say(f"{name:5s} N={lin.out_features:6d} K={K:5d} ms per call by rows: " +
                ", ".join(f"{M}:{row[M]['ms']:.3f}" for M in ROWS))
            for M in (16, 17, 44, 65):
                say(f"        {M:3d} rows kernels: " + "; ".join(f"{k} {t:.3f}" for k, t in row[M]["kernels"]))

    ex = RealExecutor(model, "cuda", graphs=True)
    V = model.config.vocab_size
    gg = torch.Generator().manual_seed(2)
    prefix = torch.randint(1, V, (128,), generator=gg).tolist()
    for n in ROWS:
        ms = []
        for rep in range(7):
            cache, _ = ex.prefill(None, prefix, final=False)
            ids = torch.randint(1, V, (n,), generator=gg).tolist()
            torch.cuda.synchronize()
            t = time.perf_counter()
            cache, tok = ex.prefill(cache, ids, final=True)
            int(tok.item())
            if rep >= 2:
                ms.append((time.perf_counter() - t) * 1e3)
            ex.flush()
        res["chunks"][n] = round(statistics.median(ms), 2)
    say("engine last chunk after a 128-token prefix (graph, head included), ms by length: " +
        ", ".join(f"{n}:{res['chunks'][n]:.2f}" for n in ROWS))
    Path("results").mkdir(exist_ok=True)
    Path("results/partial_cost_probe.json").write_text(json.dumps(res, indent=1))
    Path("results/partial_cost_probe_log.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
