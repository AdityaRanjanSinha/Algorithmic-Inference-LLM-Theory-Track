"""Piecewise CUDA graphs for one Qwen2 forward pass, with exact (oracle-identical) arithmetic.

Why: on the T4 one decode took ~34 ms and one 128-token chunk ~33 ms. The GPU maths for a decode is only a
few ms; the rest is Python and ~500 separate kernel launches per forward. A CUDA graph records a sequence of
kernel launches once and replays it with a single call, so the launch overhead disappears.

Why "piecewise": a CUDA graph needs fixed shapes, but attention reads a KV cache whose length grows every
token. Padding the cache to a fixed length would change the attention arithmetic (different kernel, longer
sums) and could flip a token. So we cut the forward pass at attention:

    segment 0      embedding + rotary angles + layer 0 up to its q, k, v           (graph)
    attention 0    cache update (torch.cat) + scaled-dot-product attention          (eager, exact cache length)
    segment 1      layer 0 after attention + layer 1 up to its q, k, v             (graph)
    ...
    segment 28     layer 27 after attention + final norm + lm_head + argmax        (graph)

Every piece calls the very same transformers modules and functions, in the same order, on the same shapes as
model(input_ids=..., past_key_values=cache) does, so the GPU runs the same kernels. Attention is called through
transformers' own attention function with the mask transformers itself builds.

Safety net: building a SegmentedForward on the GPU runs a self-check that compares its logits with the plain
transformers forward, bit for bit, for prefill and decode at several cache lengths. If anything differs, the
executor does not use graphs at all (see model_ops.py). On CPU there is no capture: the same segments run
eagerly, which is how the tests check that the segmentation reproduces transformers exactly.
"""
from __future__ import annotations

import math

import torch
from transformers import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, eager_attention_forward

from dotc import fused as _fused
from dotc import shadow as _shadow


class SegmentedForward:
    """One Qwen2 forward for a single request and a fixed number of new tokens n (1 for decode, 128 for a chunk)."""

    def __init__(self, model, n: int, device: str, capture: bool, pool=None, capture_stream=None, fused=False):
        self.model = model
        self.n = n
        self.device = device
        self.capture = capture and str(device).startswith("cuda")
        # fused=True: RMSNorm (with the residual add before it), SiLU*up and the rotary embedding run as merged
        # kernels that repeat PyTorch's arithmetic step for step (dotc/fused.py). Same bits, ~500 fewer kernels.
        self.fused = bool(fused)
        self._pending = None          # (residual, mlp_out): the residual add is done inside the next norm
        cfg = model.config
        self.cfg = cfg
        self.core = model.model
        self.layers = list(self.core.layers[: cfg.num_hidden_layers])
        self.L = len(self.layers)
        self.attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(cfg._attn_implementation, eager_attention_forward)
        heads = cfg.num_attention_heads
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
        dtype = next(model.parameters()).dtype
        self.ids = torch.zeros(1, n, dtype=torch.long, device=device)
        self.pos = torch.zeros(1, n, dtype=torch.long, device=device)
        self.arange = torch.arange(n, dtype=torch.long, device=device)
        self.attn_out = [torch.zeros(1, n, heads, hd, dtype=dtype, device=device) for _ in range(self.L)]
        self.q = [None] * self.L
        self.k = [None] * self.L
        self.v = [None] * self.L
        self.h = [None] * (self.L + 1)
        self.graphs = None
        # shadow=True (decode only, set by model_ops after check_shadow passes): attention of the new token runs
        # on a per-request float32 copy of the cache that grows by one row per token (dotc/shadow.py) instead
        # of PyTorch re-converting the whole cache every step. Same numbers, same calls.
        self.shadow = False
        # prefill_shadow=True (prompt chunks, round 19, set by model_ops after check_prefill_shadow passes): the
        # chunk's attention runs on the same per-request shadow, which then already holds the prompt when the
        # request starts decoding
        self.prefill_shadow = False
        self._sh = None
        self.heads, self.hd = heads, hd
        self.groups = heads // cfg.num_key_value_heads
        self.sf = math.sqrt(self.layers[0].self_attn.scaling)     # PyTorch: calculate_scale(...).sqrt()
        if self.fused:
            self._rope_strides = self._eager_rope_strides(heads, cfg.num_key_value_heads, hd, dtype)
        self.pool = pool          # shared CUDA-graph memory pool (graphs are only ever replayed one at a time)
        # Graphs captured on the same stream share cuBLAS's per-stream workspace, so they must never run at the
        # same time. Only the two-stream probe (tools/probe_concurrency.py) passes its own capture stream.
        self.capture_stream = capture_stream
        if self.capture:
            self._capture()

    def _eager_rope_strides(self, heads, kv_heads, hd, dtype):
        """The strides eager apply_rotary_pos_emb gives q_embed and k_embed for this n (the merged rope kernel
        writes the same layout, so the attention that follows sees an identical tensor)."""
        n, dev = self.n, self.device
        q = torch.zeros(1, n, heads * hd, dtype=dtype, device=dev).view(1, n, -1, hd).transpose(1, 2)
        k = torch.zeros(1, n, kv_heads * hd, dtype=dtype, device=dev).view(1, n, -1, hd).transpose(1, 2)
        cs = torch.zeros(1, n, hd, dtype=dtype, device=dev)
        rq, rk = apply_rotary_pos_emb(q, k, cs, cs)
        return rq.stride(), rk.stride()

    # ---------------------------------------------------------------- the pieces (same code as transformers)
    def _norm(self, norm, x, residual=None):
        """norm(residual + x) the transformers way, or merged; returns (normed, residual + x)."""
        if self.fused:
            return _fused.rms_norm(x, norm.weight, norm.variance_epsilon, residual=residual)
        s = x if residual is None else residual + x
        return norm(s), s

    def _pre_attention(self, i):
        layer = self.layers[i]
        attn = layer.self_attn
        if self._pending is not None:          # fused path: h[i] = residual + mlp_out, computed inside the norm
            residual, mlp_out = self._pending
            self._pending = None
            hidden, self.h[i] = self._norm(layer.input_layernorm, mlp_out, residual)
        else:
            hidden, _ = self._norm(layer.input_layernorm, self.h[i])
        input_shape = hidden.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)
        q = attn.q_proj(hidden).view(hidden_shape).transpose(1, 2)
        k = attn.k_proj(hidden).view(hidden_shape).transpose(1, 2)
        v = attn.v_proj(hidden).view(hidden_shape).transpose(1, 2)
        if self.fused:
            sq, sk = self._rope_strides
            self.q[i] = _fused.rope(q, self.cos, self.sin, sq)
            self.k[i] = _fused.rope(k, self.cos, self.sin, sk)
        else:
            self.q[i], self.k[i] = apply_rotary_pos_emb(q, k, self.cos, self.sin)
        self.v[i] = v

    def _post_attention(self, i):
        layer = self.layers[i]
        a = self.attn_out[i]
        a = a.reshape(*a.shape[:2], -1).contiguous()
        a = layer.self_attn.o_proj(a)
        if not self.fused:
            hidden = self.h[i] + a
            residual = hidden
            hidden = layer.post_attention_layernorm(hidden)
            hidden = layer.mlp(hidden)
            self.h[i + 1] = residual + hidden
            return
        mlp = layer.mlp
        hidden, residual = self._norm(layer.post_attention_layernorm, a, self.h[i])     # residual = h[i] + a
        hidden = mlp.down_proj(_fused.silu_mul(mlp.gate_proj(hidden), mlp.up_proj(hidden)))
        self._pending = (residual, hidden)     # h[i+1] = residual + hidden, done by the next norm

    def _segment(self, s):
        if s == 0:
            self._pending = None
            self.embeds = self.core.embed_tokens(self.ids)
            self.h[0] = self.embeds
            self.cos, self.sin = self.core.rotary_emb(self.embeds, self.pos)
            self._pre_attention(0)
        elif s < self.L:
            self._post_attention(s - 1)
            self._pre_attention(s)
        else:
            self._post_attention(self.L - 1)
            if self._pending is not None:
                residual, mlp_out = self._pending
                self._pending = None
                hidden, self.h[self.L] = self._norm(self.core.norm, mlp_out, residual)
            else:
                hidden = self.core.norm(self.h[self.L])
            self.logits = self.model.lm_head(hidden[:, slice(0, None), :])   # logits_to_keep=0, as the default
            self.tok = self.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    def _attention(self, i, cache, mask):
        layer = self.layers[i]
        attn = layer.self_attn
        k, v = cache.update(self.k[i], self.v[i], attn.layer_idx)
        if self._sh is not None:
            if self.n == 1:
                _shadow.attend(self._sh, i, self.q[i], k, v, self.attn_out[i], self.sf, self.groups)
            else:
                _shadow.attend_prefill(self._sh, i, self.q[i], k, v, mask, self.attn_out[i], self.sf, self.groups)
            return
        out, _ = self.attn_fn(attn, self.q[i], k, v, mask, dropout=0.0, scaling=attn.scaling,
                              sliding_window=attn.sliding_window, position_ids=self.pos, use_cache=True)
        self.attn_out[i].copy_(out)

    # ---------------------------------------------------------------- capture and run
    def _run_segment(self, s):
        if self.graphs is not None:
            self.graphs[s].replay()
        else:
            self._segment(s)

    @torch.inference_mode()
    def _capture(self):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):                       # warm up kernels and allocator outside the graph
                for s in range(self.L + 1):
                    self._segment(s)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graphs = []
        for s in range(self.L + 1):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool, stream=self.capture_stream):
                self._segment(s)
            graphs.append(g)
        torch.cuda.synchronize()
        self.graphs = graphs

    @torch.inference_mode()
    def run(self, cache, ids, start: int, logits: bool = True):
        """Forward n new tokens `ids` ([1, n] device tensor or list) at positions start..start+n-1, updating
        `cache` in place. Returns (argmax token [1,1], logits [1,n,V]); both are overwritten by the next run.

        logits=False (a prompt chunk that is not the last one): the cache is all that is needed, so the last
        segment (last layer's o_proj + MLP, final norm, lm_head over n rows, argmax) is NOT run. It only reads
        the last layer's attention output and hidden state, and writes no cache, so skipping it cannot change
        any cache value. Returns a stash (copies of the segment's two inputs) instead: finish(stash) replays
        the very same segment later, bit for bit, in the rare case someone needs that chunk's token (a later
        request whose whole prompt equals this 128-aligned prefix)."""
        if isinstance(ids, torch.Tensor):
            self.ids.copy_(ids.view(1, self.n))
        else:
            self.ids.copy_(torch.tensor([ids], dtype=torch.long, device=self.device), non_blocking=True)
        torch.add(self.arange, start, out=self.pos[0])
        self._run_segment(0)
        mask = create_causal_mask(config=self.cfg, inputs_embeds=self.embeds, attention_mask=None,
                                  past_key_values=cache, position_ids=self.pos)
        self._sh = None
        if self.shadow and self.n == 1 and mask is None:
            self._sh = _shadow.get(cache, self.L, self.heads, self.hd, start + 1, self.device)
        elif self.prefill_shadow and self.n > 1:
            self._sh = _shadow.get(cache, self.L, self.heads, self.hd, start + self.n, self.device)
        for i in range(self.L - 1):
            self._attention(i, cache, mask)
            self._run_segment(i + 1)
        self._attention(self.L - 1, cache, mask)
        if not logits:
            return None, (self.h[self.L - 1].clone(), self.attn_out[self.L - 1].clone())
        self._run_segment(self.L)
        return self.tok, self.logits

    @torch.inference_mode()
    def finish(self, stash):
        """Run the skipped last segment for a stashed chunk: same graph, same inputs -> same logits and token."""
        h, a = stash
        if self.graphs is not None:
            self.h[self.L - 1].copy_(h)
        else:
            self.h[self.L - 1] = h
        self.attn_out[self.L - 1].copy_(a)
        self._run_segment(self.L)
        return self.tok, self.logits


@torch.inference_mode()
def self_check(model, device, seg1: SegmentedForward | None, seg128: SegmentedForward | None, seed=0):
    """Bitwise comparison with the plain transformers forward. Returns dict(decode=bool, chunk=bool)."""
    vocab = model.config.vocab_size
    g = torch.Generator().manual_seed(seed)
    result = {"decode": seg1 is not None, "chunk": seg128 is not None}
    for plen in (128, 256, 300):
        prompt = torch.randint(1, vocab, (plen,), generator=g).tolist()
        ref, mine = None, None
        # prefill in 128-token chunks, both ways
        for s in range(0, plen, 128):
            piece = prompt[s:s + 128]
            x = torch.tensor([piece], device=device)
            out = model(input_ids=x, past_key_values=ref, use_cache=True)
            ref = out.past_key_values
            if len(piece) == 128 and seg128 is not None:
                mine = mine if mine is not None else DynamicCache(config=model.config)
                if s + 128 < plen:                  # not the last chunk: skipped head, then finished on demand
                    _, stash = seg128.run(mine, x, s, logits=False)
                    _, logits = seg128.finish(stash)
                else:
                    _, logits = seg128.run(mine, x, s)
                if not torch.equal(logits, out.logits):
                    result["chunk"] = False
            else:
                mine = model(input_ids=x, past_key_values=mine, use_cache=True).past_key_values
        for li in range(len(ref.layers)):            # caches must agree too
            if not (torch.equal(ref.layers[li].keys, mine.layers[li].keys)
                    and torch.equal(ref.layers[li].values, mine.layers[li].values)):
                result["chunk"] = False
                break
        tok = out.logits[:, -1, :].argmax(-1, keepdim=True)
        for _ in range(4):
            out = model(input_ids=tok, past_key_values=ref, use_cache=True)
            ref = out.past_key_values
            if seg1 is not None:
                _, logits = seg1.run(mine, tok, mine.get_seq_length())
                if not torch.equal(logits, out.logits):
                    result["decode"] = False
            else:
                mine = model(input_ids=tok, past_key_values=mine, use_cache=True).past_key_values
            tok = out.logits[:, -1, :].argmax(-1, keepdim=True)
    return result


@torch.inference_mode()
def check_partial(model, device, seg: SegmentedForward, seed=0) -> bool:
    """Bitwise check of a partial-chunk SegmentedForward (n < 128 tokens) against the plain transformers forward:
    once as the first chunk of a prompt (empty cache) and once after a 128-token chunk. Logits and cache."""
    from transformers import DynamicCache
    vocab = model.config.vocab_size
    g = torch.Generator().manual_seed(seed + seg.n)
    prefix = torch.randint(1, vocab, (128,), generator=g).tolist()
    piece = torch.randint(1, vocab, (seg.n,), generator=g).tolist()

    def copy(c):
        return DynamicCache(ddp_cache_data=[(l.keys, l.values) for l in c.layers])

    base = model(input_ids=torch.tensor([prefix], device=device), use_cache=True).past_key_values
    for use_prefix in (False, True):
        ref = copy(base) if use_prefix else None
        out = model(input_ids=torch.tensor([piece], device=device), past_key_values=ref, use_cache=True)
        mine = copy(base) if use_prefix else DynamicCache(config=model.config)
        _, logits = seg.run(mine, piece, 128 if use_prefix else 0)
        if not torch.equal(logits, out.logits):
            return False
        for li in range(len(mine.layers)):
            if not (torch.equal(mine.layers[li].keys, out.past_key_values.layers[li].keys)
                    and torch.equal(mine.layers[li].values, out.past_key_values.layers[li].values)):
                return False
    return True


@torch.inference_mode()
def check_shadow(model, device, seg1: SegmentedForward, contexts=(1, 37, 130, 300, 700), steps=32, seed=0):
    """Bit-for-bit check of decode attention on the per-request float32 shadow (dotc/shadow.py) against the plain
    transformers forward: for prompts of several lengths, `steps` decodes in a row (the shadow is built on the
    first one, then grows one token per step and is re-allocated bigger on the way), comparing every step's
    logits. Returns (ok, reason). The shadow is switched on by the caller only if this passes."""
    from transformers import DynamicCache
    if seg1 is None or seg1.n != 1:
        return False, "no decode graph"
    if getattr(model.config, "_attn_implementation", None) != "sdpa":
        return False, f"attention is {model.config._attn_implementation!r}, not sdpa"
    vocab = model.config.vocab_size
    g = torch.Generator().manual_seed(seed + 7)
    old_extra, old_flag = _shadow.EXTRA, seg1.shadow
    try:
        for ci, plen in enumerate(contexts):
            _shadow.EXTRA = 1 if ci % 2 else 64            # small spare room on some prompts: exercises growth
            prompt = torch.randint(1, vocab, (plen,), generator=g).tolist()
            ref = None
            for s in range(0, plen, 128):
                out = model(input_ids=torch.tensor([prompt[s:s + 128]], device=device), past_key_values=ref,
                            use_cache=True)
                ref = out.past_key_values
            mine = DynamicCache(ddp_cache_data=[(l.keys, l.values) for l in ref.layers])
            tok = out.logits[:, -1, :].argmax(-1, keepdim=True)
            seg1.shadow = True
            for step in range(steps):
                out = model(input_ids=tok, past_key_values=ref, use_cache=True)
                ref = out.past_key_values
                _, logits = seg1.run(mine, tok, mine.get_seq_length())
                if seg1._sh is None:
                    return False, (f"shadow not used at context {plen} (decode mask present, or budget "
                                   f"{_shadow._BUDGET['bytes'] // 2 ** 20} MiB too small)")
                if not torch.equal(logits, out.logits):
                    return False, f"logits differ at context {plen}, step {step}"
                tok = out.logits[:, -1, :].argmax(-1, keepdim=True)
            _shadow.release(mine)
        return True, "ok"
    finally:
        _shadow.EXTRA = old_extra
        seg1.shadow = old_flag
        seg1._sh = None


def check_prefill_shadow(model, device, segs: dict, seg1: SegmentedForward, contexts=(37, 130, 300, 700, 768),
                         steps=8, seed=0):
    """Round 19: bit-for-bit check of prompt-chunk attention on the shadow (shadow.attend_prefill) against the
    plain transformers forward. segs: {chunk length: SegmentedForward} (128 and the partial lengths). For prompts
    of several lengths every chunk's logits are compared (the first chunk takes PyTorch's is_causal path, later
    ones transformers' mask); on one prompt the shadow is made stale after the first chunk (as after a copied
    prefix), so the rebuild path runs too; then `steps` decodes continue on the same shadow (seg1, decode shadow
    on). Prompts whose last chunk length has no graph are skipped. Returns (ok, reason)."""
    from transformers import DynamicCache
    if 128 not in segs or seg1 is None:
        return False, "no chunk or decode graph"
    if getattr(model.config, "_attn_implementation", None) != "sdpa":
        return False, f"attention is {model.config._attn_implementation!r}, not sdpa"
    vocab = model.config.vocab_size
    g = torch.Generator().manual_seed(seed + 11)
    old = {n: s.prefill_shadow for n, s in segs.items()}
    old1 = seg1.shadow
    tested = 0
    try:
        for ci, plen in enumerate(contexts):
            if plen % 128 and plen % 128 not in segs:
                continue
            prompt = torch.randint(1, vocab, (plen,), generator=g).tolist()
            ref = None
            mine = DynamicCache(config=model.config)
            setattr(mine, _shadow.HINT, plen + steps + (0 if ci % 2 else 200))
            for s in range(0, plen, 128):
                ids = prompt[s:s + 128]
                out = model(input_ids=torch.tensor([ids], device=device), past_key_values=ref, use_cache=True)
                ref = out.past_key_values
                seg = segs[len(ids)]
                seg.prefill_shadow = True
                _, logits = seg.run(mine, ids, s)
                if seg._sh is None and len(ids) > 1:
                    return False, f"prefill shadow not used at context {plen} (budget too small?)"
                if not torch.equal(logits, out.logits):
                    return False, f"logits differ at context {plen}, chunk at {s}"
                if ci == 2 and s == 0:                          # stale shadow: the next chunk rebuilds it
                    sh = getattr(mine, _shadow.ATTR, None)
                    if sh:
                        sh.n = [0] * len(sh.n)
            tok = out.logits[:, -1, :].argmax(-1, keepdim=True)
            seg1.shadow = True
            for step in range(steps):
                out = model(input_ids=tok, past_key_values=ref, use_cache=True)
                ref = out.past_key_values
                _, logits = seg1.run(mine, tok, mine.get_seq_length())
                if not torch.equal(logits, out.logits):
                    return False, f"decode logits differ after prefill at context {plen}, step {step}"
                tok = out.logits[:, -1, :].argmax(-1, keepdim=True)
            _shadow.release(mine)
            tested += 1
        return (tested > 0), ("ok" if tested else "no prompt length had graphs")
    finally:
        for n, s in segs.items():
            s.prefill_shadow = old[n]
            s._sh = None
        seg1.shadow = old1
        seg1._sh = None
