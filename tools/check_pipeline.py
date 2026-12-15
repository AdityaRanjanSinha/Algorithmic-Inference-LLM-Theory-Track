"""T4 check for the pipelined token readback (run before the practice experiment, ~2 minutes).

    python tools/check_pipeline.py --inputs public-inputs.json

1. Decode cost, 4 streams round-robin: synchronous (read every token before queueing the next forward)
   vs pipelined (queue the next forward first, then read the previous token).
2. The public Burst and Pressure traces once each through the optimized engine with the pipeline on and off:
   exactness vs the oracle and the headline metric.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.driver import WallClock, replay, warmup_fixture  # noqa: E402
from bench.metrics import summarize  # noqa: E402
from bench.run_practice import load_target  # noqa: E402
from dotc.model_ops import RealExecutor  # noqa: E402
from dotc.oracle import oracle_for_fixture  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", default="public-inputs.json")
args = ap.parse_args()
model, eos = load_target("cuda")


@torch.inference_mode()
def round_robin(pipeline, streams=4, steps=30):
    ex = RealExecutor(model, "cuda", graphs=True, pipeline=pipeline)
    st = []
    for k in range(streams):
        c, t = None, None
        p = list(range(1000 + 300 * k, 1000 + 300 * k + 256))
        for s in range(0, 256, 128):
            c, t = ex.prefill(c, p[s:s + 128])
        st.append([c, t])
    torch.cuda.synchronize()
    toks = [[] for _ in range(streams)]
    pending = None
    t0 = time.perf_counter()
    for i in range(steps * streams):
        k = i % streams
        st[k][0], st[k][1] = ex.decode(st[k][0], st[k][1])
        h = ex.issue_token(st[k][1]) if pipeline else None
        if pipeline:
            if pending:
                toks[pending[0]].append(ex.resolve(pending[1]))
            pending = (k, h)
        else:
            toks[k].append(ex.to_host(st[k][1]))
    if pending:
        toks[pending[0]].append(ex.resolve(pending[1]))
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000 / (steps * streams), toks


for _ in range(2):
    round_robin(False, steps=3)
    round_robin(True, steps=3)
ms_sync, t_sync = round_robin(False)
ms_pipe, t_pipe = round_robin(True)
print(f"decode, 4 streams round-robin: synchronous {ms_sync:6.2f} ms/token   pipelined {ms_pipe:6.2f} ms/token   "
      f"same tokens: {t_sync == t_pipe}")

from submission import make_engine  # noqa: E402
data = json.loads(Path(args.inputs).read_text())
ctx = SimpleNamespace(target=model, device="cuda", eos_id=eos, max_active=8)
bad = 0
for fam in ("burst", "pressure"):
    fx = data[fam]
    want = oracle_for_fixture(model, "cuda", fx)
    for flag in ("0", "1"):   # 0 = default engine, 1 = experimental pipeline
        os.environ["DOTC_PIPELINE"] = flag
        replay(warmup_fixture(), make_engine(ctx, "optimized"), WallClock())
        eng = make_engine(ctx, "optimized")
        run = replay(fx, eng, WallClock())
        s = summarize(run, want, fam)
        key = "p95_ttft_ms" if fam == "burst" else "p95_worst_gap_ms"
        bad += s["exact_fraction"] < 1.0
        print(f"{fam:8s} pipeline {'on ' if flag == '1' else 'off'}  {key} {s[key]:8.1f} ms  makespan "
              f"{s['makespan_ms']:8.1f} ms  exact_fraction {s['exact_fraction']:.3f}  (engine pipeline={eng.pipeline})")
os.environ.pop("DOTC_PIPELINE")
print("ALL EXACT" if bad == 0 and t_sync == t_pipe else "NOT EXACT: send me this output")
