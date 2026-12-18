"""T4 check for the piecewise CUDA graphs (run before the practice experiment).

    python tools/check_graphs.py

1. Builds the graphs and runs the bitwise self-check (prefill chunk and decode vs plain transformers).
2. Times a decode and a 128-token chunk both ways (and, with graphs, a chunk inside a prompt, which skips the
   output head because nobody needs its token).
3. Runs 6 public-burst requests through the graph path and the plain path and compares every token.
"""
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.run_practice import load_target  # noqa: E402
from dotc.model_ops import RealExecutor  # noqa: E402
from dotc.oracle import oracle_tokens  # noqa: E402

model, _ = load_target("cuda")
t = time.time()
gx = RealExecutor(model, "cuda", graphs=True)
print(f"graph build + self-check: {time.time() - t:.1f} s -> {gx.graph_status}")
px = RealExecutor(model, "cuda", graphs=False)


def bench(ex, n_dec=40):
    cache, tok = ex.prefill(None, list(range(1000, 1128)))
    ex.timing_log.clear()
    for _ in range(n_dec):
        cache, tok = ex.decode(cache, tok)
    for _ in range(3):
        cache, _ = ex.prefill(cache, list(range(2000, 2128)))               # last chunk of a prompt
    for _ in range(3):
        cache, _ = ex.prefill(cache, list(range(3000, 3128)), final=False)  # a chunk inside a prompt
    dec = statistics.median(x[3] for x in ex.timing_log if x[0] == "decode")
    chk = statistics.median(x[3] for x in ex.timing_log if x[0] == "chunk" and x[1] == 128)
    nf = [x[3] for x in ex.timing_log if x[0] == "chunk_nf"]
    return dec, chk, (statistics.median(nf) if nf else None)


for name, ex in (("plain transformers", px), ("piecewise graphs", gx)):
    bench(ex, 5)
    d, c, nf = bench(ex)
    print(f"{name:20s} decode {d:6.2f} ms   128-token chunk {c:6.2f} ms" +
          (f"   chunk inside a prompt (output head skipped) {nf:6.2f} ms" if nf else ""))

from bench.prepare_inputs import ensure  # noqa: E402

data = json.loads(ensure("public-inputs.json").read_text())     # tokenises the public traces if missing
bad = 0
for r in data["burst"][:6]:
    want = oracle_tokens(model, "cuda", r["prompt_ids"], r["output_tokens"])
    cache, tok = None, None
    p = r["prompt_ids"]
    for s in range(0, len(p), 128):
        cache, tok = gx.prefill(cache, p[s:s + 128], final=s + 128 >= len(p))
    got = [gx.to_host(tok)]
    while len(got) < r["output_tokens"]:
        cache, tok = gx.decode(cache, tok)
        got.append(gx.to_host(tok))
    bad += got != want
    print(f"{r['request_id']}: {'exact' if got == want else 'MISMATCH'}")
print("ALL EXACT" if bad == 0 else f"{bad} MISMATCHES: the engine will not be exact with graphs on")
