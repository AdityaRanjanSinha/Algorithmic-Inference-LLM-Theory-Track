"""Decode attention on the per-request float32 shadow (dotc/shadow.py), bit for bit.

On the T4 the oracle's decode attention is PyTorch's "math" path (the fused kernels there do not take grouped-query
attention). CPU PyTorch would pick its own flash kernel instead, so these tests force the math path for both
sides; the real check against the T4's own choice runs at graph build (check_shadow).
"""
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from bench.driver import WallClock, replay
from dotc import shadow
from dotc.engine import Engine
from dotc.graphs import SegmentedForward, check_prefill_shadow, check_shadow
from dotc.model_ops import RealExecutor
from dotc.oracle import oracle_for_fixture
from dotc.policy import TwoClockPolicy
from tests.helpers import random_fixture, tiny_qwen


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_shadow_decodes_bitwise_equal_to_transformers(dtype):
    model = tiny_qwen(dtype, seed=3, vocab=700, hidden=256, layers=3, heads=8, kv=2, inter=512)
    shadow.set_budget(2 ** 30)
    grown = shadow.STATS["grown"]
    with sdpa_kernel(SDPBackend.MATH):
        seg1 = SegmentedForward(model, 1, "cpu", False)
        ok, why = check_shadow(model, "cpu", seg1, contexts=(1, 37, 130, 300), steps=40)
    assert ok, why
    assert shadow.STATS["grown"] > grown                 # the re-allocation path ran inside the check
    assert shadow.live_bytes() == 0                     # every shadow was freed


def test_shadow_catches_a_difference(monkeypatch):
    """Negative control: a shadow built with a slightly different scale must fail the check."""
    model = tiny_qwen(torch.float32, seed=3, vocab=700, hidden=256, layers=2, heads=8, kv=2, inter=512)
    shadow.set_budget(2 ** 30)
    with sdpa_kernel(SDPBackend.MATH):
        seg1 = SegmentedForward(model, 1, "cpu", False)
        seg1.sf = seg1.sf * (1 + 2 ** -20)
        ok, why = check_shadow(model, "cpu", seg1, contexts=(37,), steps=4)
    assert not ok and "differ" in why


def test_shadow_engine_exact_and_released():
    """Whole engine (segmented path, eager on CPU) with the shadow on: same tokens as the oracle, shadows freed,
    and a budget too small for any shadow falls back to the normal path with the same tokens."""
    model = tiny_qwen(torch.float32, seed=5, vocab=3000, hidden=256, layers=3, heads=8, kv=2, inter=512)
    fx = random_fixture(12, vocab=3000, n=14, max_prompt=400, max_out=12, pressure=True)
    with sdpa_kernel(SDPBackend.MATH):
        want = oracle_for_fixture(model, "cpu", fx)
        for budget in (2 ** 30, 1):
            shadow.set_budget(budget)
            before = dict(shadow.STATS)
            ex = RealExecutor(model, "cpu", graphs=True)
            ex.seg1.shadow = True
            got = replay(fx, Engine(ex, TwoClockPolicy()), WallClock())
            assert got["token_ids"] == want
            created = shadow.STATS["created"] - before["created"]
            assert (created > 0) if budget > 1 else (created == 0 and shadow.STATS["refused"] > before["refused"])
            ex.seg1._sh = None
            assert shadow.live_bytes() == 0, shadow.live_bytes()


def _segs(model, lengths):
    segs = {n: SegmentedForward(model, n, "cpu", False) for n in lengths}
    return segs


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_prefill_shadow_bitwise_equal_to_transformers(dtype, first):
    """Round 20: prompt chunks that fill the decode shadow (first chunk, later chunks, partial last chunk, a stale
    shadow rebuilt), then decodes on the filled shadow, equal the plain forward bit for bit."""
    model = tiny_qwen(dtype, seed=4, vocab=700, hidden=256, layers=3, heads=8, kv=2, inter=512)
    shadow.set_budget(2 ** 30)
    with sdpa_kernel(SDPBackend.MATH):
        seg1 = SegmentedForward(model, 1, "cpu", False)
        segs = _segs(model, (128, 37, 2, 44, 60))
        if first:                                   # first chunks through the round-20 first-chunk path
            segs[128].capture_first()
        ok, why = check_prefill_shadow(model, "cpu", segs, seg1, contexts=(37, 130, 300, 300 + 128 - 84, 128))
    assert ok, why
    assert shadow.live_bytes() == 0


def test_prefill_shadow_catches_a_difference():
    """Negative control: chunks that fill the shadow with a slightly different scale must fail (at the decodes)."""
    model = tiny_qwen(torch.float32, seed=4, vocab=700, hidden=256, layers=2, heads=8, kv=2, inter=512)
    shadow.set_budget(2 ** 30)
    with sdpa_kernel(SDPBackend.MATH):
        seg1 = SegmentedForward(model, 1, "cpu", False)
        segs = _segs(model, (128, 37))
        segs[128].sf = segs[128].sf * (1 + 2 ** -20)
        ok, why = check_prefill_shadow(model, "cpu", segs, seg1, contexts=(165,), steps=2)
    assert not ok and "differ" in why


def test_prefill_shadow_engine_exact_sized_once():
    """Whole engine with prompt chunks filling the decode shadow: oracle tokens, every shadow sized once from the
    request's final length (no re-allocation), all freed."""
    model = tiny_qwen(torch.float32, seed=6, vocab=3000, hidden=256, layers=3, heads=8, kv=2, inter=512)
    fx = random_fixture(13, vocab=3000, n=12, max_prompt=400, max_out=10, pressure=False)
    with sdpa_kernel(SDPBackend.MATH):
        want = oracle_for_fixture(model, "cpu", fx)
        shadow.set_budget(2 ** 30)
        before = dict(shadow.STATS)
        ex = RealExecutor(model, "cpu", graphs=True)
        ex.seg1.shadow = True
        for sg in [ex.seg128, *ex.partial.values()]:
            if sg is not None:
                sg.prefill_shadow = True
        got = replay(fx, Engine(ex, TwoClockPolicy()), WallClock())
        assert got["token_ids"] == want
        assert shadow.STATS["created"] > before["created"]
        assert shadow.STATS["grown"] == before["grown"]
        ex.seg1._sh = None
        for sg in [ex.seg128, *ex.partial.values()]:
            if sg is not None:
                sg._sh = None
        assert shadow.live_bytes() == 0, shadow.live_bytes()
