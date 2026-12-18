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

from .graphs import SegmentedForward, check_partial, self_check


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
        partial = {}
        if capture and status.get("decode") and status.get("chunk") and os.environ.get("DOTC_PARTIAL", "1") != "0":
            partial, pstat = build_partial(model, device, seg1)
            status.update(pstat)
        _GRAPHS[key] = dict(seg1=seg1 if status.get("decode") else None,
                            seg128=seg128 if status.get("chunk") else None,
                            partial=partial,
                            status=dict(status, captured=bool(capture)))
    return _GRAPHS[key]


PARTIAL_MEM_BUDGET_MIB = 3000      # stop capturing more chunk lengths beyond this much extra GPU memory


def build_partial(model, device, seg1, lengths=range(1, 128)):
    """Graphs for the shorter last prefill chunk of a prompt (1..127 tokens), all sharing one memory pool.
    Each length is kept only if check_partial finds it bit-for-bit equal to the plain forward; any failure,
    or running past the memory budget, leaves the remaining lengths on the plain forward."""
    import time as _t
    t0, partial, failed = _t.time(), {}, []
    m0 = torch.cuda.memory_allocated() if str(device).startswith("cuda") else 0
    pool = torch.cuda.graph_pool_handle() if str(device).startswith("cuda") else None
    for n in lengths:
        try:
            seg = seg1 if n == 1 else SegmentedForward(model, n, device, True, pool=pool)
            if check_partial(model, device, seg):
                partial[n] = seg
            else:
                failed.append(n)
        except Exception as e:                      # e.g. out of memory: keep what we have
            failed.append(n)
            torch.cuda.empty_cache()
            if "out of memory" in repr(e).lower():
                break
        if (torch.cuda.memory_allocated() - m0) / 2 ** 20 > PARTIAL_MEM_BUDGET_MIB:
            break
    extra = (torch.cuda.memory_allocated() - m0) / 2 ** 20 if str(device).startswith("cuda") else 0
    return partial, dict(partial_lengths=len(partial), partial_failed=failed[:20],
                         partial_mib=round(extra), partial_build_s=round(_t.time() - t0, 1))


def _ctx(cache):
    return cache.get_seq_length() if hasattr(cache, "get_seq_length") else -1


class RealExecutor:
    def __init__(self, model, device: str, graphs=None, pipeline=None):
        """graphs: None = auto (piecewise CUDA graphs on a GPU, unless DOTC_GRAPHS=0), True = use the segmented
        forward even on CPU (eagerly, for tests), False = plain transformers forward.
        pipeline: None = auto (OFF unless DOTC_PIPELINE=1; measured on the T4 it did not help, see
        docs/research-what-is-left.md), True/False = force. With the pipeline on, a
        forward pass returns as soon as its kernels are queued; the engine reads each token back one forward
        later (issue_token / resolve), so the CPU prepares the next forward while the GPU computes this one.
        Same kernels, same order, one CUDA stream: the arithmetic is unchanged."""
        self.model = model
        self.device = device
        self.cuda = str(device).startswith("cuda")
        if graphs is None:
            graphs = self.cuda and os.environ.get("DOTC_GRAPHS", "1") != "0"
        self.seg1 = self.seg128 = None
        self.partial = {}
        self.graph_status = {"enabled": False}
        if graphs:
            gr = get_graphs(model, device, capture=self.cuda)
            self.seg1, self.seg128 = gr["seg1"], gr["seg128"]
            self.partial = gr.get("partial", {})
            self.graph_status = dict(gr["status"], enabled=True)
        if pipeline is None:
            pipeline = self.cuda and os.environ.get("DOTC_PIPELINE", "0") == "1"
        self.pipeline = bool(pipeline)
        self._ring = None
        if self.pipeline and self.cuda:
            self._ring = torch.empty(256, dtype=torch.long).pin_memory()   # host slots for async token copies
        self._ring_i = 0
        self._inflight = []      # (kind, tokens, ctx, start_event, end_event, cpu_ms) awaiting GPU timing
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

    def _start(self):
        if self.pipeline and self.cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        return None

    def _finish(self, kind, n, ctx, t_cpu, ev0):
        """Record the cost of a forward. Synchronous mode: wall time after a sync. Pipelined mode: the forward's
        effective cost is max(GPU time, CPU time to queue it); GPU time is read once its end event is done."""
        if ev0 is None:
            self._sync()
            self._account(kind, n, ctx, self.now() - t_cpu)
            return
        ev1 = torch.cuda.Event(enable_timing=True)
        ev1.record()
        self._inflight.append((kind, n, ctx, ev0, ev1, self.now() - t_cpu))
        self._poll_timing()

    def _poll_timing(self, wait=False):
        while self._inflight:
            kind, n, ctx, ev0, ev1, cpu_ms = self._inflight[0]
            if not wait and not ev1.query():
                return
            ev1.synchronize()
            self._inflight.pop(0)
            self._account(kind, n, ctx, max(ev0.elapsed_time(ev1), cpu_ms))

    def _account(self, kind, n, ctx, ms):
        if kind == "decode":
            self._dec_ema += self.alpha * (ms - self._dec_ema)
            _PRIOR["decode"] = self._dec_ema
        elif n == 128:
            self._chunk_ema += self.alpha * (ms - self._chunk_ema)
            _PRIOR["chunk"] = self._chunk_ema
        self.timing_log.append((kind, n, ctx, round(ms, 3)))

    def issue_token(self, tok):
        """Start copying a [1,1] device token to the host without waiting; resolve() returns it as an int."""
        if self._ring is None:
            return tok
        slot = self._ring[self._ring_i:self._ring_i + 1]
        self._ring_i = (self._ring_i + 1) % len(self._ring)
        slot.copy_(tok.view(1), non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        return (slot, ev)

    def resolve(self, handle) -> int:
        if self._ring is None:
            return int(handle.item())
        slot, ev = handle
        ev.synchronize()                 # waits for this token only, not for forwards queued after it
        self._poll_timing()
        return int(slot[0])

    # -- model calls
    @torch.inference_mode()
    def prefill(self, cache, ids):
        t = self.now()
        ev0 = self._start()
        seg = self.seg128 if len(ids) == 128 else self.partial.get(len(ids))
        if seg is not None:
            if cache is None:
                cache = DynamicCache(config=self.model.config)     # what the model creates itself
            tok, _ = seg.run(cache, ids, cache.get_seq_length())
            tok = tok.clone()                                      # the graph's buffer is reused next call
            out_cache = cache
        else:
            x = torch.tensor([ids], dtype=torch.long)
            if self.cuda:
                x = (x.pin_memory() if self.pipeline else x).to(self.device, non_blocking=self.pipeline)
            out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
            tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)          # shape [1, 1]
            out_cache = out.past_key_values
        self._finish("chunk", len(ids), _ctx(out_cache), t, ev0)
        return out_cache, tok

    @torch.inference_mode()
    def decode(self, cache, tok):
        t = self.now()
        ev0 = self._start()
        if self.seg1 is not None:
            nxt, _ = self.seg1.run(cache, tok, cache.get_seq_length())
            nxt = nxt.clone()
            out_cache = cache
        else:
            out = self.model(input_ids=tok, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            out_cache = out.past_key_values
        self._finish("decode", 1, _ctx(out_cache), t, ev0)
        return out_cache, nxt

    def to_host(self, h) -> int:
        return int(h.item())

    def flush(self):
        self._poll_timing(wait=True)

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
