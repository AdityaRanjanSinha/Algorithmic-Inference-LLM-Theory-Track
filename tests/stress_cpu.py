"""Longer CPU exactness sweep (not part of the quick pytest run).
    python -m tests.stress_cpu --n 30
Also runs one check with Qwen2.5-1.5B's real layer shapes (2 of its 28 layers, random weights)."""
import argparse
import time

import torch

from bench.driver import WallClock, replay
from dotc.oracle import oracle_for_fixture
from submission import make_engine
from tests.helpers import context, random_fixture, tiny_qwen

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30)
args = ap.parse_args()
t0 = time.time()
bad = total = 0
for seed in range(args.n):
    dtype = torch.bfloat16 if seed % 2 else torch.float32
    model = tiny_qwen(dtype, seed=seed, hidden=256, layers=3, heads=8, kv=2, inter=512, vocab=3000)
    fx = random_fixture(100 + seed, vocab=3000, n=10 + seed % 14, max_prompt=768, max_out=24,
                        pressure=bool(seed % 3 == 0), spread_ms=300)
    want = oracle_for_fixture(model, "cpu", fx)
    for v in ("optimized", "ablation", "baseline", "graphs-path", "pipelined"):
        if v == "graphs-path":      # the CUDA-graph code path, run eagerly on CPU
            from dotc.engine import Engine
            from dotc.model_ops import RealExecutor
            from dotc.policy import TwoClockPolicy
            eng = Engine(RealExecutor(model, "cpu", graphs=True), TwoClockPolicy())
        elif v == "pipelined":      # deferred-commit engine logic (on CPU the readback itself is immediate)
            from dotc.engine import Engine
            from dotc.model_ops import RealExecutor
            from dotc.policy import TwoClockPolicy
            eng = Engine(RealExecutor(model, "cpu", graphs=True, pipeline=True), TwoClockPolicy())
        else:
            eng = make_engine(context(model), v)
        got = replay(fx, eng, WallClock())
        for r in want:
            total += 1
            if got["token_ids"][r] != want[r]:
                bad += 1
                print("MISMATCH", seed, v, r)
print(f"tiny models: {total - bad}/{total} request outputs exact ({time.time() - t0:.0f}s)")

# real Qwen2.5-1.5B shapes: hidden 1536, 12 query heads, 2 KV heads, head dim 128, MLP 8960, vocab 151936
model = tiny_qwen(torch.float32, seed=0, hidden=1536, layers=2, heads=12, kv=2, inter=8960, vocab=151936)
fx = random_fixture(5, vocab=151936, n=10, max_prompt=768, max_out=6)
want = oracle_for_fixture(model, "cpu", fx)
got = replay(fx, make_engine(context(model), "optimized"), WallClock())
ok = sum(got["token_ids"][r] == want[r] for r in want)
print(f"1.5B-shaped model: {ok}/{len(want)} exact")
