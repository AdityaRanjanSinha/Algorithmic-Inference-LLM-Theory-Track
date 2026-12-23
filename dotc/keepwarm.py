"""GPU clock keep-warm during idle gaps (round 26).

Why: the T4 lowers its SM clock from ~1590 to 585 MHz after about 1 s without work, and the first forward after
that is 26-37% slower (round 23, results/keepwarm_probe*: a 59-token prompt 33.2 vs 24.2 ms, a 768-token prompt
208 vs 161 ms). In a sparse trace the driver waits between arrivals and does not call the engine, so nothing can
run then unless it was started before the wait.

What: at the end of a step that leaves no admitted or queued work (the driver is about to wait), one tiny kernel
is launched on its own CUDA stream: a single 32-thread block that sleeps 2 us at a time (__nanosleep) and polls
a flag in pinned host memory. The GPU counts as busy, so its clock stays up, while the kernel does almost no work
(~50 W instead of ~34 W idle). At the start of the next step the flag is changed and the kernel returns
(measured 0.2 ms). It never computes anything the model uses, so outputs are unchanged.

Safeguards: the kernel stops itself after MAX_S seconds (DOTC_KEEPWARM_MAX_S, default 2) read from the GPU's own
timer, so it cannot outlive a replay by more than that; every new engine stops any running one (make_engine), an
engine that is garbage-collected stops its own, and so does process exit. DOTC_KEEPWARM=0 turns it off. Only the
optimized and ablation variants use it (the executor with CUDA graphs); the baseline never does. Declared in
the report: it changes the hardware's state, not the computation.
"""
from __future__ import annotations

import atexit
import os
import weakref

import torch

SOURCE = r"""
extern "C" __global__ void keep_warm(volatile int* flag, int gen, int max_us) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    const unsigned long long limit = (unsigned long long)max_us * 1000ull;    // globaltimer counts ns
    while (*flag == gen) {
        __nanosleep(2000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > limit) break;
    }
}
"""

_LIVE = weakref.WeakSet()
_KERNEL = {}


def enabled() -> bool:
    return os.environ.get("DOTC_KEEPWARM", "1") != "0" and torch.cuda.is_available()


def max_seconds() -> float:
    return float(os.environ.get("DOTC_KEEPWARM_MAX_S", "2.0"))


def _kernel():
    k = _KERNEL.get("k")
    if k is None:
        from torch.cuda import _utils as cu
        from .gemv_cuda import compile_cubin
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        cubin, _ = compile_cubin(SOURCE, f"{props.major}{props.minor}")
        k = _KERNEL["k"] = cu._cuda_load_module(cubin, ["keep_warm"])["keep_warm"]
    return k


class KeepWarm:
    """start() before an idle wait, stop() when work arrives. Neither call waits for the GPU."""

    def __init__(self, max_s: float | None = None):
        self.kernel = _kernel()
        self.flag = torch.zeros(1, dtype=torch.int32).pin_memory()
        self.stream = torch.cuda.Stream()
        self.gen = 0
        self.running = False
        self.max_us = int(1e6 * (max_seconds() if max_s is None else max_s))
        self.starts = 0
        _LIVE.add(self)

    def start(self):
        if self.running or self.max_us <= 0:
            return
        self.gen += 1
        self.flag[0] = self.gen                      # the kernel runs while the flag equals its generation
        self.kernel(grid=(1, 1, 1), block=(32, 1, 1), args=[self.flag, self.gen, self.max_us], stream=self.stream)
        self.running = True
        self.starts += 1

    def stop(self):
        if self.running:
            self.flag[0] = self.gen + 1_000_000      # any other value: the kernel returns at its next poll
            self.running = False


def stop_all():
    for kw in list(_LIVE):
        kw.stop()


atexit.register(stop_all)


def make(status: dict):
    """A KeepWarm for this process, or None (status gets 'keepwarm' and 'keepwarm_note')."""
    if not enabled():
        status.update(keepwarm=False, keepwarm_note="off (DOTC_KEEPWARM=0 or no GPU)")
        return None
    try:
        kw = KeepWarm()
    except Exception as e:                           # no NVRTC, old driver, ...: run without it
        status.update(keepwarm=False, keepwarm_note=f"unavailable: {e!r}"[:200])
        return None
    status.update(keepwarm=True, keepwarm_note=f"on, stops itself after {kw.max_us / 1e6:g} s")
    return kw
