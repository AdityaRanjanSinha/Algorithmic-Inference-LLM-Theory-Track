"""T4 profile of one batched decode pass (round 15): where do the ~5 ms per extra stream go?

For B = 2, 4, 8 streams (prompts of 300 tokens) it times one pass with the round-15 staged attention (the
elementwise part of attention inside the CUDA graphs) and without it (round 14), alternating, and reports for each:
  wall:  the whole pass (CUDA events),
  cpu:   how long the Python side takes to launch it (time until run() returns, before synchronizing); if cpu is
         close to wall, the GPU is waiting for the CPU and fewer launches per stream is what helps,
  gpu:   the sum of the GPU kernel times of one pass (torch.profiler), i.e. the pass time if launching were free.
Both variants are first checked bit for bit against plain decodes (dotc/bdecode.check_bdecode).

    python tools/profile_bdecode.py
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def gpu_kernel_ms(fn):
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    tot, top = 0.0, {}
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = getattr(e, "self_cuda_time_total", 0.0)
        tot += t
        top[e.key[:60]] = t / 1000.0
    best = sorted(top.items(), key=lambda kv: -kv[1])[:12]
    return tot / 1000.0, [(k, round(v, 3)) for k, v in best]


@torch.inference_mode()
def main():
    from bench.run_practice import load_target
    from dotc import bdecode, gemv
    from dotc.model_ops import RealExecutor
    model, _ = load_target("cuda")
    ex = RealExecutor(model, "cuda")
    print("build:", {k: v for k, v in ex.graph_status.items() if k.startswith("bdecode")}, flush=True)
    lin = gemv.linear if gemv.available() else bdecode.per_row_linear
    caches, toks = [], []
    for j in range(8):
        c = ex.new_cache()
        ids = torch.randint(1, model.config.vocab_size, (300,), generator=torch.Generator().manual_seed(j)).tolist()
        for s0 in range(0, 300, 128):
            c, tk = ex.prefill(c, ids[s0:s0 + 128], final=s0 + 128 >= 300)
        caches.append(c)
        toks.append(tk)
    res = {}
    for B in (2, 4, 8):
        bds = {}
        for name, flag in (("staged", "1"), ("round14", "0")):
            os.environ["DOTC_BDEC_STAGED"] = flag
            bd = bdecode.BatchedDecode(model, "cuda", B, ex.seg1, linear=lin, capture=True, pool=None)
            ok = bdecode.check_bdecode(model, "cuda", bd, steps=3)
            bds[name] = (bd, ok)
        os.environ.pop("DOTC_BDEC_STAGED", None)
        tok = [t.view(1, 1) for t in toks[:B]]
        walls = {n: [] for n in bds}
        cpus = {n: [] for n in bds}
        for rep in range(12):
            for n, (bd, _) in bds.items():
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t0 = time.perf_counter()
                a.record()
                bd.run(caches[:B], tok)
                b.record()
                t1 = time.perf_counter()
                b.synchronize()
                if rep >= 2:
                    walls[n].append(a.elapsed_time(b))
                    cpus[n].append((t1 - t0) * 1000)
        row = {}
        for n, (bd, ok) in bds.items():
            g, top = gpu_kernel_ms(lambda: bd.run(caches[:B], tok))
            row[n] = dict(exact=ok, wall_ms=round(statistics.median(walls[n]), 2),
                          cpu_launch_ms=round(statistics.median(cpus[n]), 2), gpu_kernels_ms=round(g, 2), top=top)
            print(f"B={B} {n:8s} exact {ok}  wall {row[n]['wall_ms']:6.2f} ms  cpu launch {row[n]['cpu_launch_ms']:6.2f} ms"
                  f"  gpu kernels {row[n]['gpu_kernels_ms']:6.2f} ms", flush=True)
        print(f"   top GPU ops (staged, B={B}):", row["staged"]["top"][:8], flush=True)
        res[B] = row
        del bds
        torch.cuda.empty_cache()
    t_single = []
    for rep in range(12):
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        a.record()
        ex.decode(caches[0], toks[0])
        b.record()
        t1 = time.perf_counter()
        b.synchronize()
        if rep >= 2:
            t_single.append((a.elapsed_time(b), (t1 - t0) * 1000))
    g1, top1 = gpu_kernel_ms(lambda: ex.decode(caches[1], toks[1]))
    res["single"] = dict(wall_ms=round(statistics.median(t[0] for t in t_single), 2),
                         cpu_launch_ms=round(statistics.median(t[1] for t in t_single), 2), gpu_kernels_ms=round(g1, 2),
                         top=top1)
    print(f"single decode: wall {res['single']['wall_ms']} ms  cpu launch {res['single']['cpu_launch_ms']} ms  "
          f"gpu kernels {res['single']['gpu_kernels_ms']} ms", flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/bdecode_profile.json").write_text(json.dumps(res, indent=1, default=str))
    print("wrote results/bdecode_profile.json")


if __name__ == "__main__":
    main()
