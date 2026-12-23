"""T4 probe (round 23, measurement only): can a spinning kernel keep the GPU clock up during idle gaps?

Round 9 (results/idle_probe_log.txt): after >= 1 s without work the T4's SM clock fell from 1455 to 585 MHz and the
next 59-token prefill took 32-37 ms instead of 25-27 ms; a tiny kernel every 5 ms did not help. Here a kernel runs
the whole idle time and stops when work arrives (it polls a flag in pinned host memory). Variants:
  none     nothing during the idle time (what the engine does now)
  sleep    1 block, polls the flag with __nanosleep in between (the GPU counts as busy, almost no work)
  busy1    1 block of 256 threads doing multiply-adds while it polls
  busyall  40 blocks (one per SM) doing multiply-adds while they poll
For idle gaps of 0.2, 1, 2 and 5 s: the SM clock just before work arrives (nvidia-smi), the time to stop the
spinner, and the next 59-token prompt's first token and a 768-token prompt's first token (median of 3).
Not used by the engine; enabling anything like this would be a separate decision (fairness: the baseline does not
get it), declared in the report.

    python tools/probe_keepwarm.py
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SRC = r"""
extern "C" __global__ void spin(volatile int* flag, int mode, float* sink) {
    float a = threadIdx.x * 1e-3f, b = 1.0000001f;
    while (*flag == 0) {
        if (mode == 0) {
            __nanosleep(2000);
        } else {
            #pragma unroll 1
            for (int i = 0; i < 512; ++i) a = a * b + 1e-7f;
        }
    }
    if (a == 12345.0f) sink[0] = a;
}
"""


def smi():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        return out.strip()
    except Exception as e:
        return f"n/a ({e!r})"


def main():
    from torch.cuda import _utils as cu
    from bench.run_practice import load_target
    from dotc.gemv_cuda import compile_cubin
    from dotc.model_ops import RealExecutor
    model, _ = load_target("cuda")
    ex = RealExecutor(model, "cuda")
    props = torch.cuda.get_device_properties(0)
    cubin, _ = compile_cubin(SRC, f"{props.major}{props.minor}")
    kern = cu._cuda_load_module(cubin, ["spin"])["spin"]
    flag = torch.zeros(1, dtype=torch.int32).pin_memory()
    sink = torch.zeros(1, dtype=torch.float32, device="cuda")
    side = torch.cuda.Stream()
    V = model.config.vocab_size
    g = torch.Generator().manual_seed(4)
    p59 = torch.randint(1, V, (59,), generator=g).tolist()
    p768 = torch.randint(1, V, (768,), generator=g).tolist()
    log, res = [], {}

    def say(s):
        print(s, flush=True)
        log.append(s)

    def ttft(ids):
        torch.cuda.synchronize()
        t = time.perf_counter()
        cache, tok = None, None
        for s in range(0, len(ids), 128):
            cache, tok = ex.prefill(cache, ids[s:s + 128], final=s + 128 >= len(ids))
        int(tok.item())
        ms = (time.perf_counter() - t) * 1e3
        ex.flush()
        return ms

    variants = {"none": None, "sleep": (0, 1, 32), "busy1": (1, 1, 256), "busyall": (1, props.multi_processor_count, 256)}
    for _ in range(3):
        ttft(p59), ttft(p768)
    base59 = statistics.median(ttft(p59) for _ in range(7))
    base768 = statistics.median(ttft(p768) for _ in range(5))
    res["back_to_back"] = dict(p59=round(base59, 2), p768=round(base768, 2))
    say(f"back-to-back first token: 59-token prompt {base59:.2f} ms, 768-token {base768:.2f} ms")
    say(f"GPU {props.name}, {props.multi_processor_count} SMs; after warm-up: {smi()} (MHz, W, C)")
    for idle in (0.2, 1.0, 2.0, 5.0):
        for name, v in variants.items():
            a, b, stops, clocks = [], [], [], []
            for rep in range(6):                           # reps 0-2: short prompt after the gap, 3-5: long one
                ttft(p59)                                  # back-to-back state first
                if v is not None:
                    flag[0] = 0
                    with torch.cuda.stream(side):
                        kern(grid=(v[1], 1, 1), block=(v[2], 1, 1), args=[flag, v[0], sink])
                time.sleep(idle)
                clocks.append(smi())                       # nvidia-smi takes ~50 ms: inside the gap, not timed
                if v is not None:
                    t = time.perf_counter()
                    flag[0] = 1
                    side.synchronize()
                    stops.append((time.perf_counter() - t) * 1e3)
                (a if rep < 3 else b).append(ttft(p59 if rep < 3 else p768))
            row = dict(p59=round(statistics.median(a), 2), p768=round(statistics.median(b), 2),
                       stop_ms=round(max(stops), 3) if stops else 0.0, smi=clocks)
            res[f"{idle}/{name}"] = row
            say(f"idle {idle:3.1f} s, {name:8s}: first token 59-token prompt {row['p59']:6.2f} ms, 768-token "
                f"{row['p768']:7.2f} ms, stop {row['stop_ms']:.3f} ms; clock/power/temp before work: {clocks[-1]}")
    Path("results").mkdir(exist_ok=True)
    Path("results/keepwarm_probe.json").write_text(json.dumps(res, indent=1))
    Path("results/keepwarm_probe_log.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
