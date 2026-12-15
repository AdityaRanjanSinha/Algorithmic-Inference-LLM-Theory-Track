"""The ONLY place the engine touches the model.

Every call mirrors what the oracle does for a request running alone:
  * prefill: model(input_ids=<one chunk of <=128 prompt tokens>, past_key_values=cache, use_cache=True)
  * decode:  model(input_ids=<the last committed token>, past_key_values=cache, use_cache=True)
  * next token = argmax over the logits of the last position (torch.argmax returns the lowest index
    on ties, which is the rule in the brief).
One request per forward, the same chunk boundaries (0,128,256,...), so the GPU runs the same kernels on
the same shapes as the oracle and produces the same numbers.

Cache sharing: transformers' DynamicCache grows by torch.cat (it never edits old tensors in place), so the
first b positions of any request's cache are exactly the KV of its first b tokens, forever. To reuse a
prefix we copy those b positions into a fresh DynamicCache (clone). The copy has the same values, shape,
dtype and contiguity as a cache built by computing them, so later calls behave identically.
"""
from __future__ import annotations

import time

import os

import torch
from transformers import DynamicCache

from .graphs import SegmentedForward, self_check


# Timing estimates are machine properties, not prompt-derived state, so they carry over between engines
# in the same worker (warmup -> timed replays). They only steer the scheduler's budget, never the tokens.
_PRIOR = {"decode": 25.0, "chunk": 45.0}


# Piecewise-graph forwards are built once per model and device (capturing takes a few seconds, done during the
# warmup engine), then shared by every engine in the worker. Like compiled code, they hold no request state.
def get_graphs(model, device, capture):
    _GRAPHS = model.__dict__.setdefault("_dotc_graphs", {})    # stored on the model object itself
    key = (str(device), bool(capture))
    if key not in _GRAPHS:
        try:
            seg1 = SegmentedForward(model, 1, device, capture)
            seg128 = SegmentedForward(model, 128, device, capture)
            status = self_check(model, device, seg1, seg128)
        except Exception as e:                      # any failure: fall back to the plain forward
            seg1 = seg128 = None
            status = {"decode": False, "chunk": False, "error": repr(e)[:300]}
        _GRAPHS[key] = dict(seg1=seg1 if status.get("decode") else None,
                            seg128=seg128 if status.get("chunk") else None,
                            status=dict(status, captured=bool(capture)))
    return _GRAPHS[key]


def _ctx(cache):
    return cache.get_seq_length() if hasattr(cache, "get_seq_length") else -1


class RealExecutor:
    def __init__(self, model, device: str, graphs=None):
        """graphs: None = auto (piecewise CUDA graphs on a GPU, unless DOTC_GRAPHS=0), True = use the segmented
        forward even on CPU (eagerly, for tests), False = plain transformers forward."""
        self.model = model
        self.device = device
        self.cuda = str(device).startswith("cuda")
        if graphs is None:
            graphs = self.cuda and os.environ.get("DOTC_GRAPHS", "1") != "0"
        self.seg1 = self.seg128 = None
        self.graph_status = {"enabled": False}
        if graphs:
            gr = get_graphs(model, device, capture=self.cuda)
            self.seg1, self.seg128 = gr["seg1"], gr["seg128"]
            self.graph_status = dict(gr["status"], enabled=True)
        self.t0 = time.perf_counter()
        # online cost estimates (ms), exponential moving averages; seeded with rough T4 guesses
        self._dec_ema = _PRIOR["decode"]
        self._chunk_ema = _PRIOR["chunk"]     # full 128-token chunk
        self.alpha = 0.2
        self.timing_log = []    # (kind, tokens, ctx, ms) for calibration and the report

    # -- clock and estimates
    def now(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0

    def est_decode_ms(self, ctx: int) -> float:
        return self._dec_ema

    def est_chunk_ms(self, n: int, ctx: int) -> float:
        # partial chunks cost less; keep a floor of one decode (fixed launch overhead)
        return max(self._dec_ema, self._chunk_ema * n / 128.0)

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    # -- model calls
    @torch.inference_mode()
    def prefill(self, cache, ids):
        t = self.now()
        if self.seg128 is not None and len(ids) == 128:
            if cache is None:
                cache = DynamicCache(config=self.model.config)     # what the model creates itself
            tok, _ = self.seg128.run(cache, ids, cache.get_seq_length())
            tok = tok.clone()                                      # the graph's buffer is reused next call
            out_cache = cache
        else:
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
            tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)          # shape [1, 1]
            out_cache = out.past_key_values
        self._sync()
        ms = self.now() - t
        if len(ids) == 128:
            self._chunk_ema += self.alpha * (ms - self._chunk_ema)
            _PRIOR["chunk"] = self._chunk_ema
        self.timing_log.append(("chunk", len(ids), _ctx(out_cache), round(ms, 3)))
        return out_cache, tok

    @torch.inference_mode()
    def decode(self, cache, tok):
        t = self.now()
        if self.seg1 is not None:
            nxt, _ = self.seg1.run(cache, tok, cache.get_seq_length())
            nxt = nxt.clone()
            out_cache = cache
        else:
            out = self.model(input_ids=tok, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            out_cache = out.past_key_values
        self._sync()
        ms = self.now() - t
        self._dec_ema += self.alpha * (ms - self._dec_ema)
        _PRIOR["decode"] = self._dec_ema
        self.timing_log.append(("decode", 1, _ctx(out_cache), round(ms, 3)))
        return out_cache, nxt

    def to_host(self, h) -> int:
        return int(h.item())

    def token_handle(self, t: int):
        return torch.tensor([[t]], dtype=torch.long, device=self.device)

    @torch.inference_mode()
    def clone(self, cache, length):
        """Fresh DynamicCache holding the first `length` positions of `cache` (all if None)."""
        data = []
        for layer in cache.layers:
            k, v = layer.keys, layer.values
            if length is not None:
                k, v = k[..., :length, :], v[..., :length, :]
            data.append((k, v))
        return DynamicCache(ddp_cache_data=data)   # each layer does cat([empty, k]) -> contiguous copy
