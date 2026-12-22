"""Round 20: a request's first chunk (empty cache) with attention inside the same pass (graphs.capture_first).
On CPU nothing is captured: the same steps run eagerly, which checks the path's logic against transformers."""
import pytest
import torch

from dotc.graphs import SegmentedForward, self_check
from tests.helpers import tiny_qwen


def _seg(model, fused=False):
    seg = SegmentedForward(model, 128, "cpu", False, fused=fused)
    seg.capture_first()
    assert seg.first == "eager"
    return seg


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_first_chunk_path_exact_and_used(dtype, monkeypatch):
    model = tiny_qwen(dtype, seed=3)
    seg = _seg(model)
    used = []
    orig = SegmentedForward._run_first

    def spy(self, cache, logits):
        used.append(logits)
        return orig(self, cache, logits)
    monkeypatch.setattr(SegmentedForward, "_run_first", spy)
    res = self_check(model, "cpu", SegmentedForward(model, 1, "cpu", False), seg)
    assert res["chunk"] and res["decode"]
    assert True in used and False in used          # 128-token prompt (head) and longer prompts (head skipped)


def test_first_chunk_check_catches_a_difference(monkeypatch):
    """Negative control: a first-chunk attention that differs by one scale ulp must fail the self-check."""
    model = tiny_qwen(torch.float32, seed=3)
    seg = _seg(model)
    orig = seg.attn_fn

    def off(module, q, k, v, mask, scaling=None, **kw):
        return orig(module, q, k, v, mask, scaling=scaling * (1 + 2 ** -20), **kw)
    monkeypatch.setattr(seg, "_first_attention", lambda i, _s=seg, _o=off: _first_with(_s, i, _o))
    assert self_check(model, "cpu", None, seg)["chunk"] is False


def _first_with(seg, i, fn):
    attn = seg.layers[i].self_attn
    k = torch.cat([seg._empty, seg.k[i]], dim=-2)
    v = torch.cat([seg._empty, seg.v[i]], dim=-2)
    out, _ = fn(attn, seg.q[i], k, v, None, dropout=0.0, scaling=attn.scaling,
                sliding_window=attn.sliding_window, position_ids=seg.pos, use_cache=True)
    seg.attn_out[i].copy_(out)
    seg._fkv[i] = (k, v)


def test_first_path_skipped_when_cache_not_empty():
    """A chunk after a reused prefix (cache not empty) at start 0 can't happen, but a non-empty cache at any
    start must take the normal path."""
    from transformers import DynamicCache
    model = tiny_qwen(torch.float32, seed=3)
    seg = _seg(model)
    calls = []
    seg._run_first = lambda cache, logits: calls.append(1)
    cache = DynamicCache(config=model.config)
    ids = torch.randint(1, 500, (1, 128))
    SegmentedForward.run(seg, cache, ids, 0)
    assert calls == [1]
    cache2 = model(input_ids=ids, use_cache=True).past_key_values
    SegmentedForward.run(seg, cache2, ids, 128)
    assert calls == [1]


def test_head_rows_exact_where_check_passes():
    """Round 20: segments whose output head runs on the last 16 rows match the plain forward on those rows, for
    the lengths check_head_rows accepts on this machine (CPU BLAS here; the T4 decides for itself)."""
    from dotc.graphs import check_head_rows, check_partial, same_logits
    model = tiny_qwen(torch.float32, seed=3)
    ok = check_head_rows(model, "cpu", lengths=(5, 65, 100, 128))
    assert 5 in ok                                   # <= 16 rows: nothing to cut
    a = torch.zeros(1, 4, 3)
    assert same_logits(a[:, 2:], a) and not same_logits(torch.ones(1, 2, 3), a)
    for n in sorted(ok - {5}):
        seg = SegmentedForward(model, n, "cpu", False, head_rows=16)
        assert seg.head_rows == 16
        if n == 128:
            assert self_check(model, "cpu", None, seg)["chunk"]
            seg.capture_first()
            assert self_check(model, "cpu", None, seg, seed=1)["chunk"]
        else:
            assert check_partial(model, "cpu", seg)[0]
