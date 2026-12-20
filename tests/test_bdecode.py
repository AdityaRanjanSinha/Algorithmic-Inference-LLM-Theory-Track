"""Round 13: several streams' decodes in one pass (dotc/bdecode.py), on CPU with tiny random Qwen2 models.

On CPU the multi-row product is the reference `per_row_linear` (B one-row products), so these tests check
everything around it: per-row norms, rotary embedding over B rows, q/k/v copied into the single-stream layouts,
per-stream attention (also on the float32 shadow), the output head, CUDA-graph-free segments, and the engine's
collection of decodes. Whether a FAST multi-row product keeps the bits is decided on the GPU at build time.
"""
import random

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from bench.driver import WallClock, replay
from dotc import shadow
from dotc.bdecode import BatchedDecode, check_bdecode
from dotc.engine import Engine
from dotc.graphs import SegmentedForward
from dotc.model_ops import RealExecutor
from dotc.oracle import oracle_for_fixture
from dotc.policy import BaselinePolicy, TwoClockPolicy
from dotc.sim import CostModel, SimExecutor, VirtualClock, sim_oracle
from tests.helpers import random_fixture, tiny_qwen


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("use_shadow", [False, True])
def test_batched_decode_bitwise_equal(dtype, use_shadow):
    model = tiny_qwen(dtype, seed=3, vocab=700, hidden=256, layers=3, heads=8, kv=2, inter=512)
    shadow.set_budget(2 ** 30)
    with sdpa_kernel(SDPBackend.MATH):           # the T4's decode attention path (see tests/test_shadow.py)
        seg1 = SegmentedForward(model, 1, "cpu", False)
        seg1.shadow = use_shadow
        for B in (2, 3, 8):
            ok, note = check_bdecode(model, "cpu", BatchedDecode(model, "cpu", B, seg1), steps=5)
            assert ok, note
    assert shadow.live_bytes() == 0


def test_check_catches_a_batched_matmul():
    """Negative control: one [B, K] product for all rows (the batching known to change bits) must fail."""
    model = tiny_qwen(torch.float32)
    seg1 = SegmentedForward(model, 1, "cpu", False)
    bd = BatchedDecode(model, "cpu", 4, seg1, linear=lambda x, m: F.linear(x, m.weight, m.bias))
    ok, note = check_bdecode(model, "cpu", bd, steps=2)
    assert not ok, note


def test_engine_with_batched_decode_exact():
    model = tiny_qwen(torch.float32)
    vocab = model.config.vocab_size
    rng = random.Random(5)
    steady = [dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=[rng.randrange(1, vocab) for _ in range(40 + 70 * i)],
                   output_tokens=20, steady=True) for i in range(4)]
    news = [dict(request_id=f"d{i}", arrival_ms=10 * i, prompt_ids=[rng.randrange(1, vocab) for _ in range(300)],
                 output_tokens=6) for i in range(3)]
    many = [dict(request_id=f"m{i}", arrival_ms=0, prompt_ids=[rng.randrange(1, vocab) for _ in range(3)],
                 output_tokens=12) for i in range(12)]
    for fx in (steady + news, many, random_fixture(7, vocab=vocab), random_fixture(8, vocab=vocab, pressure=True)):
        for pol in (TwoClockPolicy(), BaselinePolicy()):
            ex = RealExecutor(model, "cpu", graphs=True)
            assert ex.bdecode_ok and ex.bdecode_max == 8, ex.graph_status.get("bdecode_note")
            eng = Engine(ex, pol, reuse=True)
            got = replay(fx, eng, WallClock())
            assert got["token_ids"] == oracle_for_fixture(model, "cpu", fx)
            if fx is many:                      # 8 streams decoding at once: batched passes really ran
                assert eng.counters["bdecode_passes"] > 0, dict(eng.counters)


def test_bdecode_switch_off(monkeypatch):
    monkeypatch.setenv("DOTC_BDECODE", "0")
    model = tiny_qwen(torch.float32, seed=11)
    ex = RealExecutor(model, "cpu", graphs=True)
    assert not ex.bdecode_ok and ex.graph_status["bdecode_note"] == "off"


class _RecordingSim(SimExecutor):
    """Simulated executor that fails if a cache is released while its decode is still collected."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.released = set()

    def release(self, cache):
        self.released.add(id(cache))

    def decode_multi(self, items):
        assert not any(id(c) in self.released for c, _ in items), "cache released before its last decode ran"
        return super().decode_multi(items)

    def decode(self, cache, tok):
        assert id(cache) not in self.released
        return super().decode(cache, tok)


def test_finished_request_released_only_after_its_pass():
    cost = CostModel(bdecode_base=10.0, bdecode_per=3.0)
    rng = random.Random(1)
    fx = [dict(request_id=f"r{i}", arrival_ms=5 * i, prompt_ids=[rng.randrange(1, 50000) for _ in range(rng.randint(1, 300))],
               output_tokens=rng.randint(1, 9)) for i in range(20)]
    clock = VirtualClock()
    ex = _RecordingSim(clock, cost)
    eng = Engine(ex, TwoClockPolicy(), reuse=True)
    run = replay(fx, eng, clock)
    assert run["token_ids"] == {r["request_id"]: sim_oracle(r["prompt_ids"], r["output_tokens"]) for r in fx}
    assert eng.counters["bdecode_passes"] > 0
