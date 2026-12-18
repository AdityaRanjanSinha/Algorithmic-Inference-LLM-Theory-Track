"""T4 probe: is the first forward after an idle pause slower (GPU clocks ramping up)?

    python tools/probe_idle.py           # about 2 minutes on a T4

Why: in sparse Bursts the GPU sits idle between arrivals (the driver waits for the next release and does not
call the engine). Some GPUs drop their clocks when idle and need a moment to ramp up again, so the first
prefill after a pause could be slower than the same prefill back-to-back. That would cost exactly the traces
that are still short of full points (sparse bursts, a single short request).

What it does: builds the engine's graphs, then times the same work (a 59-token prompt prefill + 3 decodes,
like the single-request held-out trace) back-to-back, and after idle pauses of 0.2, 1, 2 and 5 s. Also tries
a "keep-alive" variant: a background thread that launches one tiny GPU kernel every 5 ms during the pause.
Prints the median times, the SM clock / power / temperature from nvidia-smi, and a verdict.

Nothing in the engine changes; a keep-alive would only be built if the penalty is real and large.
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotc.model_ops import RealExecutor  # noqa: E402


def smi():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,pstate",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:
        return f"n/a ({e!r})"


def main():
    from bench.run_practice import load_target
    model, _ = load_target("cuda")
    ex = RealExecutor(model, "cuda")
    print("graphs:", {k: ex.graph_status.get(k) for k in ("decode", "chunk", "partial_lengths")}, flush=True)
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(1, model.config.vocab_size, (59,), generator=g).tolist()

    def work():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cache, tok = ex.prefill(None, prompt)
        ex.to_host(tok)
        t1 = time.perf_counter()
        for _ in range(3):
            cache, tok = ex.decode(cache, tok)
            ex.to_host(tok)
        t2 = time.perf_counter()
        return (t1 - t0) * 1000, (t2 - t1) * 1000 / 3

    def keepalive(stop):
        x = torch.zeros(1, device="cuda")
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            while not stop.is_set():
                x.add_(1)
                time.sleep(0.005)

    for _ in range(5):
        work()
    rows = {}
    b2b = [work() for _ in range(15)]
    rows["back-to-back"] = b2b
    print("clocks right after back-to-back work:", smi(), flush=True)
    for pause in (0.2, 1.0, 2.0, 5.0):
        res = []
        for _ in range(5):
            time.sleep(pause)
            res.append(work())
        rows[f"after {pause:g} s idle"] = res
    print("clocks after a 5 s pause (sampled now):", smi(), flush=True)
    for pause in (2.0, 5.0):
        res = []
        for _ in range(5):
            stop = threading.Event()
            th = threading.Thread(target=keepalive, args=(stop,), daemon=True)
            th.start()
            time.sleep(pause)
            stop.set()
            th.join()
            res.append(work())
        rows[f"after {pause:g} s idle + keep-alive"] = res
    base_p = statistics.median(x[0] for x in b2b)
    base_d = statistics.median(x[1] for x in b2b)
    print(f"\n{'condition':34s} {'prefill (59 tok) ms':>20s} {'decode ms':>10s}")
    out = {}
    for k, v in rows.items():
        p, d = statistics.median(x[0] for x in v), statistics.median(x[1] for x in v)
        out[k] = dict(prefill_ms=round(p, 2), decode_ms=round(d, 2))
        print(f"{k:34s} {p:20.2f} {d:10.2f}")
    worst = max(out[k]["prefill_ms"] for k in out if "keep" not in k) - base_p
    verdict = (f"idle penalty on the first prefill: up to {worst:.1f} ms "
               + ("(worth a closer look)" if worst > 2.0 else "(negligible: nothing to build)"))
    print("\n" + verdict)
    Path("results").mkdir(exist_ok=True)
    Path("results/idle_probe.json").write_text(json.dumps(dict(rows=out, verdict=verdict, smi_end=smi()), indent=1))
    print("wrote results/idle_probe.json")


if __name__ == "__main__":
    main()
