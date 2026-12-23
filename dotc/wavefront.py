"""Wavefront prefill (round 21): the chunks of one prompt in flight together, every kernel unchanged.

The oracle prefills a prompt in 128-token chunks, one after another. Chunk c needs, at layer l, the keys and values
of the earlier chunks at layer l (attention) and its own hidden state from layer l-1. Nothing else. So chunk c may
run layer l as soon as chunk c-1 has written its layer-l keys and values: a diagonal "wavefront", like a pipeline
across layers. With P chunks the critical path is about P + 28 layer steps instead of 28 x P.

Why the bits cannot change: every chunk runs exactly the kernels it runs on the sequential path (the same 128-row
products, the same attention call with the same mask on a key/value tensor laid out the same way, contiguous like
DynamicCache's torch.cat makes it). Only WHEN a kernel runs changes, never WHAT it computes. That is the difference
from batching (rounds 2 and 12), which merged rows into bigger products and changed cuBLAS's summation order.

Why it might be faster on a T4: a 128-row chunk underfills the GPU. q/o use 12-24 thread blocks and k/v 2-16 on 40
SMs, down needs 1.5 waves; while one chunk's small products run, most SMs idle. Several chunks in flight on separate
CUDA streams fill them. (Round 18 measured the upper bound of merging rows at 1.21x; concurrency of whole layers
can also overlap attention and the elementwise kernels.) Whether the T4 gains is measured by tools/probe_wavefront.py.

Implementation: P chunk runners (SegmentedForward objects with their own buffers, not captured themselves), one
static key/value buffer per layer for the whole prompt, and one CUDA graph with P streams: chunk c on stream c, an
event after each chunk's key/value copy, chunk c waits for chunks 0..c-1 of the same layer before its attention.
On CPU the same steps run chunk after chunk (a valid order of the same dependency graph), which is how the tests
check the arithmetic against transformers.
"""
from __future__ import annotations

import torch
from transformers import DynamicCache
from transformers.masking_utils import create_causal_mask

from dotc.graphs import SegmentedForward

CHUNK = 128


class WavefrontPrefill:
    """Prefill of an empty cache with a prompt of exactly P full chunks (P x 128 tokens) in one pass."""

    def __init__(self, model, P: int, device, capture: bool, fused=False, streams: int = 0, pool=None):
        self.model, self.P, self.device = model, P, device
        self.capture = capture and str(device).startswith("cuda")
        self.S = streams or P
        cfg = model.config
        self.L = cfg.num_hidden_layers
        dtype = next(model.parameters()).dtype
        kvh = cfg.num_key_value_heads
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        T = P * CHUNK
        self.K = [torch.zeros(1, kvh, T, hd, dtype=dtype, device=device) for _ in range(self.L)]
        self.V = [torch.zeros(1, kvh, T, hd, dtype=dtype, device=device) for _ in range(self.L)]
        self.run_ = [SegmentedForward(model, CHUNK, device, False, fused=fused) for _ in range(P)]
        for c, r in enumerate(self.run_):
            torch.add(r.arange, c * CHUNK, out=r.pos[0])
        # the mask transformers builds for chunk c (cache of c*128 tokens before it): None for c = 0
        self.masks = []
        like = torch.zeros(1, CHUNK, 1, dtype=dtype, device=device)
        for c, r in enumerate(self.run_):
            if c == 0:
                past = DynamicCache(config=cfg)
            else:
                z = torch.zeros(1, kvh, c * CHUNK, hd, dtype=dtype, device=device)
                past = DynamicCache(ddp_cache_data=[(z, z)] * self.L)
            self.masks.append(create_causal_mask(config=cfg, inputs_embeds=like, attention_mask=None,
                                                 past_key_values=past, position_ids=r.pos))
        self.graph = None
        self.pool = pool
        if self.capture:
            self._capture()

    # ------------------------------------------------------------------ one chunk's work
    def _attention(self, c, l):
        r = self.run_[c]
        attn = r.layers[l].self_attn
        a, b = c * CHUNK, (c + 1) * CHUNK
        K = self.K[l][:, :, :b, :].contiguous()        # = torch.cat of the chunks so far (DynamicLayer.update)
        V = self.V[l][:, :, :b, :].contiguous()
        out, _ = r.attn_fn(attn, r.q[l], K, V, self.masks[c], dropout=0.0, scaling=attn.scaling,
                           sliding_window=attn.sliding_window, position_ids=r.pos, use_cache=True)
        r.attn_out[l].copy_(out)

    def _chunk(self, c, events=None, final=True):
        """All of chunk c. events[c][l] is recorded after its layer-l keys/values are in the buffer; before its
        layer-l attention it waits for every earlier chunk's event of that layer (GPU path)."""
        r = self.run_[c]
        a, b = c * CHUNK, (c + 1) * CHUNK
        for l in range(self.L):
            r._segment(l)
            self.K[l][:, :, a:b, :].copy_(r.k[l])
            self.V[l][:, :, a:b, :].copy_(r.v[l])
            if events is not None:
                events[c][l].record()
                for j in range(c):
                    torch.cuda.current_stream().wait_event(events[j][l])
            self._attention(c, l)
        if final and c == self.P - 1:
            r._segment(self.L)

    def _all(self):
        if not self.capture:
            for c in range(self.P):
                self._chunk(c)
            return
        cur = torch.cuda.current_stream()
        streams = self._streams
        for s in streams:
            s.wait_stream(cur)
        events = [[torch.cuda.Event() for _ in range(self.L)] for _ in range(self.P)]
        for c in range(self.P):
            with torch.cuda.stream(streams[c % self.S]):
                self._chunk(c, events)
        for s in streams:
            cur.wait_stream(s)

    @torch.inference_mode()
    def _capture(self):
        self._streams = [torch.cuda.Stream() for _ in range(self.S)]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._all()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            self._all()
        torch.cuda.synchronize()
        self.graph = g

    # ------------------------------------------------------------------ use
    @torch.inference_mode()
    def run(self, ids):
        """ids: P*128 token ids. Returns (DynamicCache equal to the sequential prefill's, last token [1,1],
        logits of the last chunk)."""
        x = ids if isinstance(ids, torch.Tensor) else torch.tensor(ids, dtype=torch.long)
        x = x.view(-1).to(self.device)
        for c, r in enumerate(self.run_):
            r.ids.copy_(x[c * CHUNK:(c + 1) * CHUNK].view(1, CHUNK))
        if self.graph is not None:
            self.graph.replay()
        else:
            self._all()
        cache = DynamicCache(config=self.model.config)
        T = self.P * CHUNK
        for l in range(self.L):
            cache.update(self.K[l][:, :, :T, :], self.V[l][:, :, :T, :], l)
        last = self.run_[-1]
        return cache, last.tok, last.logits


@torch.inference_mode()
def check_wavefront(model, device, wf: WavefrontPrefill, seed=0, trials=2):
    """Bit-for-bit: the wavefront's cache and last logits against the plain transformers forward in 128-token
    chunks (what the oracle runs). Returns (ok, reason)."""
    from dotc.graphs import same_logits
    vocab = model.config.vocab_size
    g = torch.Generator().manual_seed(seed + 31 + wf.P)
    for t in range(trials):
        ids = torch.randint(1, vocab, (wf.P * CHUNK,), generator=g).tolist()
        ref = None
        for s in range(0, len(ids), CHUNK):
            out = model(input_ids=torch.tensor([ids[s:s + CHUNK]], device=device), past_key_values=ref, use_cache=True)
            ref = out.past_key_values
        cache, tok, logits = wf.run(ids)
        if not same_logits(logits, out.logits):
            return False, f"P={wf.P}: last chunk logits differ (trial {t})"
        for l in range(len(ref.layers)):
            if not (torch.equal(cache.layers[l].keys, ref.layers[l].keys)
                    and torch.equal(cache.layers[l].values, ref.layers[l].values)):
                return False, f"P={wf.P}: cache differs at layer {l} (trial {t})"
    return True, "ok"
