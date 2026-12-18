"""T4 probe: would CUDA graphs for partial prefill chunks (the last, shorter-than-128 chunk of most prompts)
be exact and worth it? Research only; the engine does not use them yet.

    python tools/probe_partial_chunks.py

For a few chunk lengths n: capture a SegmentedForward for n tokens, compare its logits and cache bit for bit
with the plain transformers forward (with and without a 128-token prefix in the cache), and time both. Also
reports capture time and GPU memory per captured length, to judge capturing all 127 lengths during warmup.
"""
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.run_practice import load_target  # noqa: E402
from dotc.graphs import SegmentedForward  # noqa: E402
from dotc.model_ops import RealExecutor  # noqa: E402

model, _ = load_target("cuda")
ex = RealExecutor(model, "cuda", graphs=False)
g = torch.Generator().manual_seed(0)
V = model.config.vocab_size
prefix = torch.randint(1, V, (128,), generator=g).tolist()
print(f"{'n':>4} {'capture s':>9} {'MiB':>6} {'exact':>6} {'plain ms':>9} {'graph ms':>9}")
for n in (1, 7, 33, 64, 100, 127, 128):
    torch.cuda.synchronize()
    m0 = torch.cuda.memory_allocated()
    t = time.time()
    seg = SegmentedForward(model, n, "cuda", capture=True)
    torch.cuda.synchronize()
    cap_s, mib = time.time() - t, (torch.cuda.memory_allocated() - m0) / 2 ** 20
    piece = torch.randint(1, V, (n,), generator=g).tolist()
    exact = True
    for use_prefix in (False, True):
        with torch.inference_mode():
            base = None
            if use_prefix:
                base = model(input_ids=torch.tensor([prefix], device="cuda"), use_cache=True).past_key_values
            ref_cache = ex.clone(base, None) if base is not None else None
            out = model(input_ids=torch.tensor([piece], device="cuda"), past_key_values=ref_cache, use_cache=True)
            from transformers import DynamicCache
            mine = ex.clone(base, None) if base is not None else DynamicCache(config=model.config)
            _, logits = seg.run(mine, piece, 128 if use_prefix else 0)
            exact &= torch.equal(logits, out.logits)
            for li in range(len(mine.layers)):
                exact &= torch.equal(mine.layers[li].keys, out.past_key_values.layers[li].keys)
                exact &= torch.equal(mine.layers[li].values, out.past_key_values.layers[li].values)
    times = {"plain": [], "graph": []}
    with torch.inference_mode():
        base = model(input_ids=torch.tensor([prefix], device="cuda"), use_cache=True).past_key_values
        for rep in range(25):
            for kind in ("plain", "graph"):
                c = ex.clone(base, None)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if kind == "plain":
                    model(input_ids=torch.tensor([piece], device="cuda"), past_key_values=c, use_cache=True)
                else:
                    seg.run(c, piece, 128)
                torch.cuda.synchronize()
                if rep >= 5:
                    times[kind].append((time.perf_counter() - t0) * 1000)
    print(f"{n:4d} {cap_s:9.2f} {mib:6.0f} {str(exact):>6} {statistics.median(times['plain']):9.2f} "
          f"{statistics.median(times['graph']):9.2f}", flush=True)
    del seg
    torch.cuda.empty_cache()
