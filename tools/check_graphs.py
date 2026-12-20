"""T4 check for the piecewise CUDA graphs (run before the practice experiment).

    python tools/check_graphs.py

1. Builds the graphs and runs the bitwise self-check (prefill chunk and decode vs plain transformers).
2. Times a decode and a 128-token chunk both ways (and, with graphs, a chunk inside a prompt, which skips the
   output head because nobody needs its token).
3. If the merged elementwise kernels are in use (dotc/fused.py, round 9): times the same graphs with them on and
   off, alternately, so the difference is not a clock or temperature drift.
4. If decode attention runs on the per-request float32 shadow (dotc/shadow.py, round 10): times decodes with it
   on and off, alternately, at contexts of about 128, 512 and 1024 tokens.
5. If several full prompt chunks can share one forward pass (dotc/multi.py, round 12): times a 768-token prompt
   as 6 single chunks vs one multi pass, and 2 chunks vs one pass of 2, alternately.
6. Runs 6 public-burst requests through the graph path and the plain path and compares every token.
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

    shadow_was, on[0].shadow = on[0].shadow, False      # compare the merged kernels alone (round 10 has its own A/B)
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
    on[0].shadow = shadow_was
    med = {k: {kk: round(statistics.median(v), 2) for kk, v in d.items()} for k, d in res.items()}
    print(f"merged kernels ON : decode {med['on']['decode']:6.2f} ms   chunk {med['on']['chunk']:6.2f} ms   "
          f"inner chunk {med['on']['chunk_nf']:6.2f} ms")
    print(f"merged kernels OFF: decode {med['off']['decode']:6.2f} ms   chunk {med['off']['chunk']:6.2f} ms   "
          f"inner chunk {med['off']['chunk_nf']:6.2f} ms   (same graphs, alternating, context ~520-580)")


if gx.graph_status.get("fused"):
    ab_fused()
else:
    print("merged kernels not in use:", gx.graph_status.get("fused_note"))


def ab_shadow():
    """Decode attention on the float32 shadow vs PyTorch's own path (round 10): same decode graph, alternating
    10 decodes each, 4 rounds, at three context lengths. The ON side includes building the shadow once."""
    from transformers import DynamicCache
    from dotc import shadow
    from dotc.model_ops import get_graphs
    gr = get_graphs(model, "cuda", True)
    s1, s128 = gr["seg1"], gr["seg128"]
    ids = torch.randint(1, model.config.vocab_size, (1, 128), device="cuda")
    tok = torch.tensor([[1234]], device="cuda")

    def timed(fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000

    line = []
    for ctx in (128, 512, 1024):
        base = DynamicCache(config=model.config)
        for _ in range(ctx // 128):
            s128.run(base, ids, base.get_seq_length(), logits=False)
        caches = {f: DynamicCache(ddp_cache_data=[(l.keys, l.values) for l in base.layers]) for f in (True, False)}
        res = {True: [], False: []}
        for rnd in range(4):
            for flag in (True, False):
                s1.shadow = flag
                c = caches[flag]
                for _ in range(10):
                    res[flag].append(timed(lambda: s1.run(c, tok, c.get_seq_length())[0].item()))
        shadow.release(caches[True])
        on, off = statistics.median(res[True]), statistics.median(res[False])
        line.append(f"~{ctx}: ON {on:6.2f} / OFF {off:6.2f} ms")
    s1.shadow = bool(gx.graph_status.get("shadow"))
    print("decode attention shadow, decode time by context: " + ";  ".join(line))
    print(f"shadow counters: {shadow.STATS}, live now {shadow.live_bytes() // 2 ** 20} MiB")


if gx.graph_status.get("shadow"):
    ab_shadow()
else:
    print("decode attention shadow not in use:", gx.graph_status.get("shadow_note"))

def ab_multi():
    """A 768-token prompt: 6 chunks one by one on the graph path vs one multi pass (round 12), alternately; and
    2 chunks vs a pass of 2 (what a step with a small budget would do)."""
    ids = torch.randint(1, model.config.vocab_size, (768,)).tolist()

    def single(P):
        c = gx.new_cache()
        for j in range(P):
            gx.prefill(c, ids[128 * j:128 * (j + 1)], final=j == P - 1)
        return c

    def multi(P):
        c = gx.new_cache()
        gx.prefill_multi([(c, ids[128 * j:128 * (j + 1)], j == P - 1) for j in range(P)])
        return c

    def timed(fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000

    res = {}
    for P in (2, 6):
        for name, fn in (("single", single), ("multi", multi)):
            fn(P)
        r = {"single": [], "multi": []}
        for _ in range(5):
            for name, fn in (("single", single), ("multi", multi)):
                r[name].append(timed(lambda: fn(P)))
        res[P] = {k: round(statistics.median(v), 1) for k, v in r.items()}
    print("multi-chunk prefill: " + ";  ".join(f"{P} chunks: one by one {v['single']} ms, one pass {v['multi']} ms "
                                             f"({v['single'] / v['multi']:.2f}x)" for P, v in res.items()))
    print("multi calibration:", {k: v for k, v in gx.graph_status.get("calibration_ms", {}).items() if "multi" in k},
          "per-chunk projections:", gx.graph_status.get("multi_slice"))


if gx.graph_status.get("multi"):
    ab_multi()
else:
    print("multi-chunk prefill not in use:", gx.graph_status.get("multi_note"))


def ab_bdecode():
    """Round 13: B streams' decodes one after another on the graph path vs one batched pass, alternately."""
    vocab = model.config.vocab_size
    caches, toks = [], []
    for j in range(8):
        c = gx.new_cache()
        ids = torch.randint(1, vocab, (300,)).tolist()
        tok = None
        for s in range(0, 300, 128):
            c, tok = gx.prefill(c, ids[s:s + 128], final=s + 128 >= 300)
        caches.append(c)
        toks.append(tok)

    def timed(fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000

    res = {}
    for B in (2, 4, 8):
        if B > gx.bdecode_max:
            continue
        r = {"single": [], "batched": []}
        for _ in range(5):
            r["single"].append(timed(lambda: [gx.decode(caches[b], toks[b]) for b in range(B)]))
            r["batched"].append(timed(lambda: gx.decode_multi([(caches[b], toks[b]) for b in range(B)])))
        res[B] = {k: round(statistics.median(v), 1) for k, v in r.items()}
    for c in caches:
        gx.release(c)
    print("batched decode: " + ";  ".join(f"{B} streams: one by one {v['single']} ms, one pass {v['batched']} ms "
                                         f"({v['single'] / v['batched']:.2f}x)" for B, v in res.items()))
    print("batched decode build:", {k: v for k, v in gx.graph_status.items() if k.startswith("bdecode")})


if gx.graph_status.get("bdecode"):
    ab_bdecode()
else:
    print("batched decode not in use:", gx.graph_status.get("bdecode_note"))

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
