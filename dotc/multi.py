"""Several 128-token prompt chunks in ONE forward pass, with the oracle's exact bits (round 12, DOTC_MULTI).

The oracle prefills every prompt in 128-token chunks, one forward per chunk. A forward is mostly matrix
products (the linear layers), and in a matrix product every output row depends only on its own input row. On
the T4, cuBLAS's tensor-core kernels add up the products of each output in a fixed chain that does not depend on
how many rows the call has (no split of the sum between thread blocks), so the rows of a 768-row call carry the
same bits as the same rows in six 128-row calls. tools/probe_multichunk.py measures this per matrix shape; the
build-time check below repeats it on whole forwards before the engine may use it.

What one multi pass does, layer by layer, for P chunks (of one prompt and/or of several prompts):
  * norms: per chunk, on exactly the oracle's [1, 128, H] shape (a norm's mean is a reduction whose split could
    depend on the number of rows, so we never give it more rows than the oracle does);
  * q/k/v, o, gate/up/down projections: one call over all 128*P rows (the weights are read once, the GPU is
    better filled); any projection that fails the bitwise check runs per chunk instead (`slice_linear`);
  * rotary embedding, residual adds, SiLU x up: elementwise, so the row count cannot matter;
  * attention: per chunk, in the oracle's order, each chunk with the mask the oracle builds for it: a chunk of
    a prompt attends to the cache of the chunks before it, which earlier pieces of the same pass have already
    appended at this layer.
The last layer stops after attention and hands each chunk's two inputs of the last segment (hidden state and
attention output) to the executor, which finishes final chunks with the very graph segment the single-chunk path
uses (last layer's MLP, final norm, output head over the chunk's 128 rows, argmax) and keeps the rest lazy.

Only full 128-token chunks go through a multi pass. A shorter last chunk of a prompt runs on the single path.
"""
from __future__ import annotations

import os

import torch
from transformers import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, eager_attention_forward

from dotc import fused as _fused

CHUNK = 128
LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def enabled() -> bool:
    return os.environ.get("DOTC_MULTI", "0") != "0"      # off by default: exact on the T4 but slower (round 12)


def max_chunks() -> int:
    return int(os.environ.get("DOTC_MULTI_MAX", "8"))


class _ShellLayer:
    """Just enough of a cache layer for create_causal_mask: it only asks for lengths."""


def _shell(model, past):
    if past == 0:
        return DynamicCache(config=model.config)
    cfg = model.config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    z = torch.zeros(1, cfg.num_key_value_heads, 1, hd, dtype=model.dtype, device=model.device)
    z = z.expand(1, cfg.num_key_value_heads, past, hd)
    return DynamicCache(ddp_cache_data=[(z, z)] * cfg.num_hidden_layers)


class MultiForward:
    def __init__(self, model, device, fused=False, slice_linear=()):
        self.model, self.device = model, device
        self.cfg = model.config
        self.core = model.model
        self.layers = list(self.core.layers[: self.cfg.num_hidden_layers])
        self.L = len(self.layers)
        self.fused = bool(fused)
        self.slice_linear = set(slice_linear)
        self.attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(self.cfg._attn_implementation, eager_attention_forward)
        self._masks = {}

    def mask(self, embeds, past, pos):
        key = past
        m = self._masks.get(key, False)
        if m is False:
            m = create_causal_mask(config=self.cfg, inputs_embeds=embeds, attention_mask=None,
                                   past_key_values=_shell(self.model, past), position_ids=pos)
            if len(self._masks) > 64:
                self._masks.clear()
            self._masks[key] = m
        return m

    def _norm(self, mod, x, sl, residual=None):
        """Per-chunk norm(residual + x); returns (normed, residual + x), both over all rows."""
        if self.fused:
            outs = [_fused.rms_norm(x[:, s], mod.weight, mod.variance_epsilon,
                                    residual=None if residual is None else residual[:, s]) for s in sl]
            return torch.cat([o[0] for o in outs], dim=1), torch.cat([o[1] for o in outs], dim=1)
        h = x if residual is None else residual + x
        return torch.cat([mod(h[:, s]) for s in sl], dim=1), h

    def _lin(self, name, mod, x, sl):
        if name in self.slice_linear:
            return torch.cat([mod(x[:, s]) for s in sl], dim=1)
        return mod(x)

    @torch.inference_mode()
    def run(self, pieces):
        """pieces: list of (cache, ids, start): full 128-token chunks in the oracle's order (chunks of one prompt
        consecutive, in order; `start` = that chunk's first position). Appends every chunk's K/V to its cache.
        Returns, per piece, the stash (hidden state, attention output) that SegmentedForward.finish takes."""
        dev = self.device
        P = len(pieces)
        R = CHUNK * P
        sl = [slice(CHUNK * j, CHUNK * (j + 1)) for j in range(P)]
        ids = torch.tensor([[t for _, ch, _ in pieces for t in ch]], dtype=torch.long, device=dev)
        pos = torch.tensor([[st + i for _, _, st in pieces for i in range(CHUNK)]], dtype=torch.long, device=dev)
        embeds = self.core.embed_tokens(ids)
        cos, sin = self.core.rotary_emb(embeds, pos)
        masks = [self.mask(embeds[:, s], st, pos[:, s]) for (_, _, st), s in zip(pieces, sl)]
        h = embeds
        pending = None                      # fused path: (residual, mlp_out), added inside the next norm
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            if pending is not None:
                x, h = self._norm(layer.input_layernorm, pending[1], sl, residual=pending[0])
                pending = None
            else:
                x, _ = self._norm(layer.input_layernorm, h, sl)
            shape = (1, R, -1, attn.head_dim)
            q = self._lin("q_proj", attn.q_proj, x, sl).view(shape).transpose(1, 2)
            k = self._lin("k_proj", attn.k_proj, x, sl).view(shape).transpose(1, 2)
            v = self._lin("v_proj", attn.v_proj, x, sl).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            a = torch.empty(1, R, q.shape[1], attn.head_dim, dtype=q.dtype, device=dev)
            for (cache, _, st), s, m in zip(pieces, sl, masks):
                kk, vv = cache.update(k[:, :, s], v[:, :, s], attn.layer_idx)
                o, _ = self.attn_fn(attn, q[:, :, s], kk, vv, m, dropout=0.0, scaling=attn.scaling,
                                    sliding_window=attn.sliding_window, position_ids=pos[:, s], use_cache=True)
                a[:, s] = o
            if i == self.L - 1:
                return [(h[:, s].clone(), a[:, s].clone()) for s in sl]
            a = self._lin("o_proj", attn.o_proj, a.reshape(1, R, -1), sl)
            mlp = layer.mlp
            if self.fused:
                x, r = self._norm(layer.post_attention_layernorm, a, sl, residual=h)
                y = self._lin("down_proj", mlp.down_proj,
                              _fused.silu_mul(self._lin("gate_proj", mlp.gate_proj, x, sl),
                                              self._lin("up_proj", mlp.up_proj, x, sl)), sl)
                pending = (r, y)
            else:
                h = h + a
                x, _ = self._norm(layer.post_attention_layernorm, h, sl)
                y = self._lin("down_proj", mlp.down_proj,
                              mlp.act_fn(self._lin("gate_proj", mlp.gate_proj, x, sl))
                              * self._lin("up_proj", mlp.up_proj, x, sl), sl)
                h = h + y
        raise AssertionError("unreachable")


@torch.inference_mode()
def finish_eager(model, stash):
    """The last segment for a stash, eagerly (used when there is no graph for it): last layer after attention,
    final norm, output head over the chunk's rows, argmax of the last row. Same modules as transformers."""
    h, a = stash
    layer = model.model.layers[model.config.num_hidden_layers - 1]
    a = layer.self_attn.o_proj(a.reshape(*a.shape[:2], -1).contiguous())
    h = h + a
    r = h
    h = r + layer.mlp(layer.post_attention_layernorm(h))
    logits = model.lm_head(model.model.norm(h))
    return logits[:, -1, :].argmax(dim=-1, keepdim=True), logits


@torch.inference_mode()
def check_multi(model, device, mf: MultiForward, finish, seed=0):
    """Bit-for-bit check against the plain transformers forward, chunk by chunk (the oracle): every layer's K/V
    and the logits of each prompt's last chunk. Cases: one 640-token prompt in one pass; two prompts (384 + 256
    tokens) in one pass; one 512-token prompt in two passes of two chunks. finish(stash) -> logits.
    Returns (ok, note)."""
    vocab = model.config.vocab_size
    g = torch.Generator().manual_seed(seed + 99)

    def oracle(ids):
        cache, out = None, None
        for s in range(0, len(ids), CHUNK):
            out = model(input_ids=torch.tensor([ids[s:s + CHUNK]], device=device), past_key_values=cache,
                        use_cache=True)
            cache = out.past_key_values
        return cache, out.logits

    def same_cache(a, b):
        return all(torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values) for x, y in zip(a.layers, b.layers))

    def pieces(ids, cache, first=0, count=None):
        ch = [(cache, ids[s:s + CHUNK], s) for s in range(0, len(ids), CHUNK)]
        return ch[first:first + count] if count else ch[first:]

    A = torch.randint(1, vocab, (640,), generator=g).tolist()
    B = torch.randint(1, vocab, (384,), generator=g).tolist()
    C = torch.randint(1, vocab, (256,), generator=g).tolist()
    D = torch.randint(1, vocab, (512,), generator=g).tolist()
    cases = []
    cA = DynamicCache(config=model.config)
    st = mf.run(pieces(A, cA))
    cases.append(("one prompt, 5 chunks, one pass", [(cA, A, st[-1])]))
    cB, cC = DynamicCache(config=model.config), DynamicCache(config=model.config)
    st = mf.run(pieces(B, cB) + pieces(C, cC))
    cases.append(("two prompts, one pass", [(cB, B, st[2]), (cC, C, st[-1])]))
    cD = DynamicCache(config=model.config)
    mf.run(pieces(D, cD, 0, 2))
    st = mf.run(pieces(D, cD, 2, 2))
    cases.append(("one prompt, two passes", [(cD, D, st[-1])]))
    for label, items in cases:
        for cache, ids, stash in items:
            ref_cache, ref_logits = oracle(ids)
            if not same_cache(cache, ref_cache):
                return False, f"{label}: K/V cache differs"
            logits = finish(stash)
            if not torch.equal(logits, ref_logits[:, ref_logits.shape[1] - logits.shape[1]:]):   # head_rows: last rows
                return False, f"{label}: logits differ"
    return True, "ok"


@torch.inference_mode()
def failing_linears(model, device, rows=(256, 512, 1024), seed=0):
    """Which projection kinds give different bits per row with more rows than 128 (random inputs, all layers'
    shapes are the same, so layer 0 stands for all). The multi pass runs those per chunk."""
    g = torch.Generator(device=device).manual_seed(seed)
    layer = model.model.layers[0]
    mods = dict(q_proj=layer.self_attn.q_proj, k_proj=layer.self_attn.k_proj, v_proj=layer.self_attn.v_proj,
                o_proj=layer.self_attn.o_proj, gate_proj=layer.mlp.gate_proj, up_proj=layer.mlp.up_proj,
                down_proj=layer.mlp.down_proj)
    bad = []
    for name, mod in mods.items():
        K = mod.weight.shape[1]
        X = torch.randn(1, max(rows), K, generator=g, device=device).to(mod.weight.dtype)
        ref = torch.cat([mod(X[:, c * CHUNK:(c + 1) * CHUNK]) for c in range(max(rows) // CHUNK)], dim=1)
        for M in rows:
            if not torch.equal(mod(X[:, :M]), ref[:, :M]):
                bad.append(name)
                break
    return bad
