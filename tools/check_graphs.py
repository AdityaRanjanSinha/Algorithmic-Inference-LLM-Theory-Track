"""T4 check for the piecewise CUDA graphs (run before the practice experiment).

    python tools/check_graphs.py

1. Builds the graphs and runs the bitwise self-check (prefill chunk and decode vs plain transformers).
2. Times a decode and a 128-token chunk both ways (and, with graphs, a chunk inside a prompt, which skips the
   output head because nobody needs its token).
3. If the merged elementwise kernels are in use (dotc/fused.py, round 9): times the same graphs with them on and
   off, alternately, so the difference is not a clock or temperature drift.
4. Runs 6 public-burst requests through the graph path and the plain path and compares every token.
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



def ab_fused():
    """Merged kernels on vs off: the same graph code, measured alternately at context ~600 (round 9)."""
    from transformers import DynamicCache
    from dotc.graphs import SegmentedForward
    from dotc.model_ops import get_graphs
    gr = get_graphs(model, "cuda", True)
    on = (gr["seg1"], gr["seg128"])
    off = (SegmentedForward(model, 1, "cuda", True, fused=False), SegmentedForward(model, 128, "cuda", True, fused=False))
    ids = torch.randint(1, model.config.vocab_size, (1, 128), device="cuda")
    tok = torch.tensor([[1234]], device="cuda")

    def fresh(seg128, ctx=512):
        c = DynamicCache(config=model.config)
        for _ in range(ctx // 128):
            seg128.run(c, ids, c.get_seq_length(), logits=False)
        return c

    def timed(fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000

    res = {"on": {"decode": [], "chunk": [], "chunk_nf": []}, "off": {"decode": [], "chunk": [], "chunk_nf": []}}
    caches = {"on": fresh(on[1]), "off": fresh(off[1])}
    for rnd in range(6):
        for name, (s1, s128) in (("on", on), ("off", off)):
            c = caches[name]
            for _ in range(10):
                res[name]["decode"].append(timed(lambda: s1.run(c, tok, c.get_seq_length())[0].item()))
            base = c.get_seq_length()
            for final in (True, False):
                cc = DynamicCache(ddp_cache_data=[(l.keys[..., :base, :], l.values[..., :base, :]) for l in c.layers])
                res[name]["chunk" if final else "chunk_nf"].append(
                    timed(lambda: s128.run(cc, ids, base, logits=final)))
    med = {k: {kk: round(statistics.median(v), 2) for kk, v in d.items()} for k, d in res.items()}
    print(f"merged kernels ON : decode {med['on']['decode']:6.2f} ms   chunk {med['on']['chunk']:6.2f} ms   "
          f"inner chunk {med['on']['chunk_nf']:6.2f} ms")
    print(f"merged kernels OFF: decode {med['off']['decode']:6.2f} ms   chunk {med['off']['chunk']:6.2f} ms   "
          f"inner chunk {med['off']['chunk_nf']:6.2f} ms   (same graphs, alternating, context ~520-580)")


if gx.graph_status.get("fused"):
    ab_fused()
else:
    print("merged kernels not in use:", gx.graph_status.get("fused_note"))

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
