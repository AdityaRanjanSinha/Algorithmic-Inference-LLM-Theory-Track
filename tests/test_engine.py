"""CPU tests. Run: python -m pytest -q tests

What they prove:
  * the engine's tokens equal an independent oracle, token for token, for all three variants, on traces with
    repeated prompts, shared prefixes, 1-token prompts, chunk-boundary lengths, 1-token outputs, >8 requests;
  * the contract: exact token counts, <=8 commits per request per step, ints only (the driver enforces it);
  * the kit's synthetic canary (ties -> lowest id, keep going after EOS);
  * the harness can detect a real arithmetic change (negative control: chunk size 64, or batching).
What they cannot prove: GPU (T4) kernels and FP16 rounding; that needs bench/run_practice.py on Colab.
"""
import json
from pathlib import Path

import pytest
import torch

from bench.driver import WallClock, replay
from dotc.oracle import oracle_for_fixture, oracle_tokens
from submission import make_engine
from tests.helpers import context, random_fixture, tiny_qwen

HERE = Path(__file__).parent


def run(model, fixture, variant):
    eng = make_engine(context(model), variant)
    return replay(fixture, eng, WallClock()), eng


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("seed", range(4))
def test_exact_vs_oracle(dtype, seed):
    model = tiny_qwen(dtype, seed=seed)
    fx = random_fixture(seed, n=14, pressure=(seed % 2 == 1))
    want = oracle_for_fixture(model, "cpu", fx)
    for variant in ("optimized", "ablation", "baseline"):
        got, eng = run(model, fx, variant)
        for rid in want:
            assert got["token_ids"][rid] == want[rid], (variant, rid)
        if variant == "optimized":
            assert eng.counters["reused_prompt_tokens"] + eng.counters["copied_tokens"] > 0


def test_reuse_actually_saves_work():
    model = tiny_qwen()
    p = list(range(1, 300))
    fx = [dict(request_id="a", arrival_ms=0, prompt_ids=p, output_tokens=6),
          dict(request_id="b", arrival_ms=0, prompt_ids=p[:256], output_tokens=4),   # 2 shared chunks
          dict(request_id="c", arrival_ms=0, prompt_ids=p, output_tokens=9)]         # identical prompt, longer
    want = oracle_for_fixture(model, "cpu", fx)
    got, eng = run(model, fx, "optimized")
    assert got["token_ids"] == want
    assert eng.counters["chunks"] == 3            # a: 3 chunks; b and c reuse instead of computing
    assert eng.counters["copied_tokens"] >= 6     # c copies a's 6 tokens, then continues on its own


def test_canary():
    data = json.loads((HERE / "adapter-canary.json").read_text())
    rows = torch.tensor(data["next_token_logits"], dtype=torch.float32)
    # torch.argmax picks the lowest index on ties, as the rules require
    assert [int(r.argmax()) for r in rows] == data["expected_token_ids"]

    class CanaryModel(torch.nn.Module):   # returns the fixture's logits row for the current position
        def forward(self, input_ids, past_key_values=None, use_cache=True):
            from types import SimpleNamespace
            n = (past_key_values or 0) + input_ids.shape[1]
            i = n - len(data["request"]["prompt_ids"])
            logits = torch.zeros(1, input_ids.shape[1], rows.shape[1])
            logits[0, -1] = rows[i]
            return SimpleNamespace(logits=logits, past_key_values=n)

    from dotc.engine import Engine
    from dotc.model_ops import RealExecutor
    from dotc.policy import TwoClockPolicy

    class Ex(RealExecutor):
        def clone(self, cache, length):
            return cache if length is None else length

    for policy in (TwoClockPolicy(),):
        eng = Engine(Ex(CanaryModel(), "cpu"), policy)
        out = replay([data["request"]], eng, WallClock())
        assert out["token_ids"]["adapter-canary"] == data["expected_token_ids"]   # continues past EOS (0)


def test_contract_more_than_eight_requests_and_counts():
    model = tiny_qwen()
    fx = [dict(request_id=f"r{i}", arrival_ms=0, prompt_ids=[i + 1] * (i * 37 % 300 + 1),
               output_tokens=(i * 7) % 20 + 1) for i in range(20)]
    got, _ = run(model, fx, "optimized")   # driver raises on >8 commits/step, extra tokens, non-int
    for r in fx:
        assert len(got["token_ids"][r["request_id"]]) == r["output_tokens"]


def test_mutation_is_detected():
    """Sensitivity check for the harness: break prefix reuse on purpose (drop the last reused KV position)
    and confirm the comparison with the oracle catches it. If this test ever passes with the bug in place,
    our 'exact' checks would be meaningless."""
    from dotc.engine import Engine
    from dotc.model_ops import RealExecutor
    from dotc.policy import TwoClockPolicy

    class BuggyExecutor(RealExecutor):
        def clone(self, cache, length):
            c = super().clone(cache, None if length is None else length - 1)
            return c

    model = tiny_qwen(seed=1)
    p = list(range(3, 400))
    fx = [dict(request_id="a", arrival_ms=0, prompt_ids=p, output_tokens=8),
          dict(request_id="b", arrival_ms=0, prompt_ids=p[:256] + [7, 8, 9], output_tokens=8)]
    want = oracle_for_fixture(model, "cpu", fx)
    eng = Engine(BuggyExecutor(model, "cpu"), TwoClockPolicy())
    got = replay(fx, eng, WallClock())
    assert got["token_ids"]["a"] == want["a"]
    assert got["token_ids"]["b"] != want["b"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_segmented_forward_engine_exact(dtype):
    """The CUDA-graph code path, run eagerly on CPU: same tokens as the independent oracle, end to end."""
    from dotc.engine import Engine
    from dotc.model_ops import RealExecutor
    from dotc.policy import TwoClockPolicy
    model = tiny_qwen(dtype, seed=4, vocab=3000, hidden=256, layers=3, heads=8, kv=2, inter=512)
    fx = random_fixture(11, vocab=3000, n=14, max_prompt=400, max_out=10, pressure=True)
    want = oracle_for_fixture(model, "cpu", fx)
    ex = RealExecutor(model, "cpu", graphs=True)
    assert ex.graph_status["decode"] and ex.graph_status["chunk"]
    got = replay(fx, Engine(ex, TwoClockPolicy()), WallClock())
    assert got["token_ids"] == want


def test_self_check_catches_a_difference():
    """The startup self-check must fail if the segmented forward is not identical (here: final norm skipped)."""
    from dotc.graphs import SegmentedForward, self_check
    model = tiny_qwen(seed=2)
    seg = SegmentedForward(model, 1, "cpu", capture=False)
    real_norm = seg.core.norm
    seg.core = type("C", (), {})()
    for name in ("embed_tokens", "rotary_emb", "layers"):
        setattr(seg.core, name, getattr(model.model, name))
    seg.core.norm = lambda h: h                     # the bug
    assert self_check(model, "cpu", seg, None)["decode"] is False
    assert real_norm is model.model.norm


def test_pipelined_commits_exact_and_in_contract():
    """Deferred (pipelined) commits: same tokens as the oracle, every token emitted in the step that computed
    it, never more than 8 per request per step, including identical prompts and shared prefixes."""
    import torch
    from bench.driver import WallClock, replay
    from dotc.engine import Engine
    from dotc.model_ops import RealExecutor
    from dotc.oracle import oracle_for_fixture
    from dotc.policy import TwoClockPolicy
    from tests.helpers import random_fixture, tiny_qwen
    model = tiny_qwen(torch.float32)
    for seed in range(4):
        fx = random_fixture(seed, pressure=seed % 2 == 1)
        want = oracle_for_fixture(model, "cpu", fx)
        eng = Engine(RealExecutor(model, "cpu", graphs=True, pipeline=True), TwoClockPolicy())
        assert eng.pipeline
        got = replay(fx, eng, WallClock())
        assert got["token_ids"] == want
        assert not eng._pending
        assert all(t is not None for r in eng.active for t in r.tokens)


def test_partial_chunk_segments_exact():
    """Segmented forwards for partial chunks (n < 128) match transformers bit for bit, and an engine that
    uses them for every last chunk still matches the oracle."""
    import torch
    from bench.driver import WallClock, replay
    from dotc.engine import Engine
    from dotc.graphs import SegmentedForward, check_partial
    from dotc.model_ops import RealExecutor
    from dotc.oracle import oracle_for_fixture
    from dotc.policy import TwoClockPolicy
    from tests.helpers import random_fixture, tiny_qwen
    for dtype in (torch.float32, torch.bfloat16):
        model = tiny_qwen(dtype)
        for n in (1, 5, 72, 127):
            assert check_partial(model, "cpu", SegmentedForward(model, n, "cpu", False))[0]
    model = tiny_qwen(torch.float32)
    ex = RealExecutor(model, "cpu", graphs=True)
    ex.partial = {n: SegmentedForward(model, n, "cpu", False) for n in range(1, 128)}
    used = []
    orig = SegmentedForward.run

    def spy(self, cache, ids, start, logits=True):
        used.append(self.n)
        return orig(self, cache, ids, start, logits)
    SegmentedForward.run = spy
    try:
        for seed in range(3):
            fx = random_fixture(seed)
            want = oracle_for_fixture(model, "cpu", fx)
            got = replay(fx, Engine(ex, TwoClockPolicy()), WallClock())
            assert got["token_ids"] == want
    finally:
        SegmentedForward.run = orig
    assert any(1 < n < 128 for n in used)


def test_skipped_output_head_exact_and_prefix_token_materialized(monkeypatch):
    """Non-final 128-token chunks skip the output head (last layer's MLP, norm, lm_head). Outputs stay exact,
    the head really is skipped, and a later request whose WHOLE prompt equals a 128-aligned prefix of an
    earlier prompt still gets the right first token (computed on demand from the stashed segment inputs).
    The multi-chunk path (off by default since round 19) is switched on here so both paths are covered."""
    monkeypatch.setenv("DOTC_MULTI", "1")
    import random
    import torch
    from bench.driver import WallClock, replay
    from dotc.engine import Engine
    from dotc.model_ops import RealExecutor
    from dotc.oracle import oracle_for_fixture
    from dotc.policy import BaselinePolicy, TwoClockPolicy
    from tests.helpers import random_fixture, tiny_qwen
    model = tiny_qwen(torch.float32)
    vocab = model.config.vocab_size
    rng = random.Random(7)
    long = [rng.randrange(1, vocab) for _ in range(300)]
    fx = [dict(request_id="a", arrival_ms=0, prompt_ids=long, output_tokens=5),
          dict(request_id="b", arrival_ms=1, prompt_ids=long[:256], output_tokens=4),   # = 2 stored chunks
          dict(request_id="c", arrival_ms=2, prompt_ids=long[:128], output_tokens=3),   # = 1 stored chunk
          dict(request_id="d", arrival_ms=3, prompt_ids=long[:128] + [5, 6, 7], output_tokens=3)]
    for multi in (False, True):          # single-chunk path, and full chunks gathered into multi passes
        for pol in (TwoClockPolicy(), BaselinePolicy()):
            ex = RealExecutor(model, "cpu", graphs=True)
            ex.multi_ok = ex.multi_ok and multi
            eng = Engine(ex, pol, reuse=True)
            got = replay(fx, eng, WallClock())
            assert got["token_ids"] == oracle_for_fixture(model, "cpu", fx)
            # the head really was skipped (the baseline policy runs one chunk per step, so never a multi pass)
            kind = "multi" if multi and isinstance(pol, TwoClockPolicy) else "chunk_nf"
            assert any(k == kind for k, *_ in ex.timing_log)
            assert eng.counters["materialized_tokens"] >= 1             # and computed when a prefix needed it
    for seed in range(3):
        fx = random_fixture(seed)
        got = replay(fx, Engine(RealExecutor(model, "cpu", graphs=True), TwoClockPolicy()), WallClock())
        assert got["token_ids"] == oracle_for_fixture(model, "cpu", fx)
