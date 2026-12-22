"""Round 12: several full prompt chunks in one forward pass (dotc/multi.py), on CPU with a tiny random Qwen2.

On CPU (float32), like on the T4 (float16, checked by tools/probe_multichunk.py and at build time), a matrix
product's rows do not depend on how many rows the call has, so a multi pass must reproduce the oracle bit for bit.
"""
import random

import pytest

import torch

from bench.driver import WallClock, replay
from dotc.engine import Engine
from dotc.model_ops import RealExecutor
from dotc.oracle import oracle_for_fixture
from dotc.policy import BaselinePolicy, TwoClockPolicy
from tests.helpers import random_fixture, tiny_qwen


@pytest.fixture(autouse=True)
def _multi_on(monkeypatch):
    """The multi-chunk path is off by default since round 19 (exact on the T4 but slower); these tests switch it
    on (a test that wants it off sets DOTC_MULTI=0 itself)."""
    monkeypatch.setenv("DOTC_MULTI", "1")


def test_multi_built_and_checked():
    model = tiny_qwen(torch.float32)
    ex = RealExecutor(model, "cpu", graphs=True)
    assert ex.graph_status.get("multi") is True, ex.graph_status.get("multi_note")
    assert ex.multi_ok


def test_check_multi_catches_a_wrong_pass():
    """Negative control: a multi pass that skips one chunk's attention mask must fail the build-time check."""
    from dotc import multi as M
    model = tiny_qwen(torch.float32)
    ex = RealExecutor(model, "cpu", graphs=True)
    mf = M.MultiForward(model, "cpu")
    real = mf.mask
    mf.mask = lambda embeds, past, pos: None if past == 128 else real(embeds, past, pos)
    ok, note = M.check_multi(model, "cpu", mf, lambda st: ex.seg128.finish(st)[1])
    assert not ok, note


def test_engine_with_multi_passes_exact():
    model = tiny_qwen(torch.float32)
    vocab = model.config.vocab_size
    rng = random.Random(3)
    lone = [dict(request_id="a", arrival_ms=0, prompt_ids=[rng.randrange(1, vocab) for _ in range(768)],
                 output_tokens=4)]
    base = [rng.randrange(1, vocab) for _ in range(700)]
    near = [dict(request_id=f"n{i}", arrival_ms=0, prompt_ids=base + [rng.randrange(1, vocab) for _ in range(i + 1)],
                 output_tokens=3) for i in range(5)]
    same = [dict(request_id=f"s{i}", arrival_ms=i, prompt_ids=base[:512], output_tokens=3) for i in range(3)]
    for fx in (lone, near, same, random_fixture(5, vocab=vocab), random_fixture(6, vocab=vocab, pressure=True)):
        for pol in (TwoClockPolicy(), BaselinePolicy()):
            ex = RealExecutor(model, "cpu", graphs=True)
            eng = Engine(ex, pol, reuse=True)
            got = replay(fx, eng, WallClock())
            assert got["token_ids"] == oracle_for_fixture(model, "cpu", fx)
    # the lone 768-token prompt really ran as one pass of 6 chunks under the two-clock policy
    ex = RealExecutor(model, "cpu", graphs=True)
    eng = Engine(ex, TwoClockPolicy(), reuse=True)
    replay(lone, eng, WallClock())
    assert eng.counters["multi_passes"] == 1 and eng.counters["multi_chunks"] == 6, dict(eng.counters)


def test_multi_switch_off(monkeypatch):
    model = tiny_qwen(torch.float32, seed=1)          # a fresh model: graphs are built per model object
    monkeypatch.setenv("DOTC_MULTI", "0")
    ex = RealExecutor(model, "cpu", graphs=True)
    assert not ex.multi_ok and ex.graph_status.get("multi") is False


def test_last_chunks_held_in_one_pass():
    """Four 256-token prompts at time zero (a Pressure-like start): with last chunks held, their first tokens
    come from multi passes, never one prompt's last chunk alone, and every output stays exact."""
    model = tiny_qwen(torch.float32)
    vocab = model.config.vocab_size
    rng = random.Random(9)
    fx = [dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=[rng.randrange(1, vocab) for _ in range(256)],
               output_tokens=6, steady=True) for i in range(4)]
    fx.append(dict(request_id="d0", arrival_ms=0, prompt_ids=[rng.randrange(1, vocab) for _ in range(384)],
                   output_tokens=3, steady=False))
    ex = RealExecutor(model, "cpu", graphs=True)
    assert ex.multi_finals
    eng = Engine(ex, TwoClockPolicy(), reuse=True)
    eng.trace_on = True
    got = replay(fx, eng, WallClock())
    assert got["token_ids"] == oracle_for_fixture(model, "cpu", fx)
    finals = [e for e in eng.trace if e["ev"] == "chunk" and e["rid"].startswith("s")]
    assert all(e.get("multi", 1) > 1 for e in finals), finals
