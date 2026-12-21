"""Decode several requests' next tokens in ONE pass, each with the oracle's exact bits (round 13, DOTC_BDECODE).

A decode multiplies one hidden-state row by every weight matrix. cuBLAS does that with a matrix-vector kernel,
and stacking B rows into one product switches to a different kernel and changes the bits. This module runs B
streams' decodes as one pass in which:
  * every linear layer goes through `linear(x [B, K], module) -> [B, N]`, which must give each row exactly the
    bits of F.linear on that row alone ([1, 1, K]); the exact multi-row kernel (dotc/gemv.py, built from the
    summation order recovered by tools/probe_gemv_order.py) reads each weight once for all B rows. The reference
    `per_row_linear` (B separate F.linear calls) is exact by construction and is what the CPU tests use;
  * RMSNorm runs per row on [1, 1, H] (its mean is a reduction whose split may depend on the number of rows);
  * embedding, rotary embedding, residual adds and SiLU x up are elementwise, so the number of rows cannot
    change them;
  * attention runs per request on its own cache, with q copied into exactly the layout the single-stream
    decode gives it, so the attention calls are identical to the single-stream ones (float32 shadow when the
    single-stream decode uses it);
  * the output head goes through `linear` too, then argmax per row (argmax keeps the lowest index on ties
    whatever order it scans in).

Like SegmentedForward, the pieces between attentions are captured as CUDA graphs (one set per B).
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, eager_attention_forward

from dotc import fused as _fused
from dotc import shadow as _shadow


def enabled() -> bool:
    return os.environ.get("DOTC_BDECODE", "1") != "0"


def per_row_linear(x, mod):
    """Reference: B separate one-row products, exactly what the single-stream decode computes. Exact by
    construction but no faster (each row reads the whole weight again); the CPU tests use it."""
    return torch.cat([F.linear(x[b:b + 1].view(1, 1, -1), mod.weight, mod.bias).view(1, -1)
                      for b in range(x.shape[0])], dim=0)


def bcast_linear(x, mod):
    """B one-row products in ONE strided-batched cuBLAS call, the weight broadcast over the batch (stride 0, no
    copy). Exact only if cuBLAS runs the same one-row code for every batch item (tools/probe_bcast_batch.py and
    the build-time check decide); faster only if the items share weight reads through the L2 cache."""
    B, K = x.shape
    N = mod.weight.shape[0]
    wt = mod.weight.t().unsqueeze(0).expand(B, K, N)
    xb = x.view(B, 1, K)
    if mod.bias is not None:
        return torch.baddbmm(mod.bias.view(1, 1, N).expand(B, 1, N), xb, wt).view(B, N)
    return torch.bmm(xb, wt).view(B, N)


def max_streams() -> int:
    return max(2, int(os.environ.get("DOTC_BDECODE_MAX", "8")))


def candidate_linears(device):
    """Row-exact multi-row products to try, best first. DOTC_BDECODE_LINEAR=<name> keeps only that one.
    On CPU only the reference (tests); on the GPU only candidates that can be faster than B single decodes."""
    cands = []
    if str(device).startswith("cuda"):
        try:
            from dotc import gemv as _gemv            # exact multi-row GEMV kernel (once the T4 order data exists)
            if _gemv.available():
                cands.append(("gemv", _gemv.linear))
        except ImportError:
            pass
        cands.append(("bcast", bcast_linear))
    else:
        cands.append(("per_row", per_row_linear))
    only = os.environ.get("DOTC_BDECODE_LINEAR")
    if only:
        allc = dict(cands + [("per_row", per_row_linear), ("bcast", bcast_linear)])
        cands = [(only, allc[only])] if only in allc else []
    return cands


class BatchedDecode:
    def __init__(self, model, device, B: int, seg1, linear=per_row_linear, capture=False, pool=None):
        """seg1: the single-stream SegmentedForward (n=1) whose numbers we must reproduce (its fused flag, its
        q/k layout and its shadow setting are copied)."""
        self.model, self.device, self.B = model, device, B
        cfg = model.config
        self.cfg, self.core = cfg, model.model
        self.layers = list(self.core.layers[: cfg.num_hidden_layers])
        self.L = len(self.layers)
        self.linear = linear
        self.fused = seg1.fused
        self.seg1 = seg1
        self.heads = cfg.num_attention_heads
        self.hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.heads
        self.groups = seg1.groups
        self.sf = seg1.sf
        self.attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(cfg._attn_implementation, eager_attention_forward)
        dtype = next(model.parameters()).dtype
        dev = device
        self.ids = torch.zeros(1, B, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, B, dtype=torch.long, device=dev)
        # the single-stream layouts of q, k, v as they enter attention (q, k after rotary embedding)
        self.q_layout, self.k_layout, self.v_layout = self._single_layouts(dtype)
        self.qb = [[torch.empty_strided((1, self.heads, 1, self.hd), self.q_layout, dtype=dtype, device=dev)
                    for _ in range(B)] for _ in range(self.L)]
        kvh = cfg.num_key_value_heads
        self.kb = [[torch.empty_strided((1, kvh, 1, self.hd), self.k_layout, dtype=dtype, device=dev)
                    for _ in range(B)] for _ in range(self.L)]
        self.vb = [[torch.empty_strided((1, kvh, 1, self.hd), self.v_layout, dtype=dtype, device=dev)
                    for _ in range(B)] for _ in range(self.L)]
        self.attn_out = [torch.zeros(B, 1, self.heads, self.hd, dtype=dtype, device=dev) for _ in range(self.L)]
        # round 15 (DOTC_BDEC_STAGED): the elementwise part of every stream's attention runs inside the graphs:
        # the new token's K*sf and V rows (stage), the scaled float32 query (qf, single-stream layout), and the
        # float32 -> float16 conversion of the outputs (obuf -> attn_out). Outside the graphs, per stream and
        # layer, only the cache append, one shadow copy, two products and the softmax are left.
        self.staged = os.environ.get("DOTC_BDEC_STAGED", "1") != "0"
        if self.staged:
            f32 = torch.float32
            self.stage = [torch.zeros(B, 2, self.heads, self.hd, dtype=f32, device=dev) for _ in range(self.L)]
            self.qf = [[torch.empty_strided((1, self.heads, 1, self.hd), self.q_layout, dtype=f32, device=dev)
                        for _ in range(B)] for _ in range(self.L)]
            self.obuf = [torch.zeros(B, self.heads, 1, self.hd, dtype=f32, device=dev) for _ in range(self.L)]
        self.h = [None] * (self.L + 1)
        self._pending = None
        self.graphs = None
        self.pool = pool
        self.capture = capture and str(device).startswith("cuda")
        if self.capture:
            self._capture()

    def _single_layouts(self, dtype):
        """Strides of q, k (after rotary embedding) and v in the single-stream decode (n = 1)."""
        n, dev, hd = 1, self.device, self.hd
        attn = self.layers[0].self_attn
        x = torch.zeros(1, n, self.cfg.hidden_size, dtype=dtype, device=dev)
        q = attn.q_proj(x).view(1, n, -1, hd).transpose(1, 2)
        k = attn.k_proj(x).view(1, n, -1, hd).transpose(1, 2)
        v = attn.v_proj(x).view(1, n, -1, hd).transpose(1, 2)
        if self.fused:
            sq, sk = self.seg1._rope_strides
        else:
            cs = torch.zeros(1, n, hd, dtype=dtype, device=dev)
            rq, rk = apply_rotary_pos_emb(q, k, cs, cs)
            sq, sk = rq.stride(), rk.stride()
        return sq, sk, v.stride()

    # ---------------------------------------------------------------- pieces
    def _norm_rows(self, norm, x, residual=None):
        """Per-row norm(residual + x) on [1, 1, H] views; returns (normed [B,1,H], residual + x [B,1,H])."""
        B = self.B
        if self.fused:
            s = x if residual is None else torch.empty_like(x)
            out = torch.empty_like(x)
            for b in range(B):
                o, sb = _fused.rms_norm(x[b:b + 1], norm.weight, norm.variance_epsilon,
                                        residual=None if residual is None else residual[b:b + 1])
                out[b:b + 1].copy_(o)
                if residual is not None:
                    s[b:b + 1].copy_(sb)
            return out, s
        s = x if residual is None else residual + x
        return torch.cat([norm(s[b:b + 1]) for b in range(B)], dim=0), s

    def _pre_attention(self, i):
        layer = self.layers[i]
        attn = layer.self_attn
        if self._pending is not None:
            residual, mlp_out = self._pending
            self._pending = None
            hidden, self.h[i] = self._norm_rows(layer.input_layernorm, mlp_out, residual)
        else:
            hidden, _ = self._norm_rows(layer.input_layernorm, self.h[i])
        x = hidden.view(self.B, -1)
        # rows are laid out as a "sequence" of B tokens for the elementwise rotary step: [1, heads, B, hd]
        q = self.linear(x, attn.q_proj).view(1, self.B, -1, self.hd).transpose(1, 2)
        k = self.linear(x, attn.k_proj).view(1, self.B, -1, self.hd).transpose(1, 2)
        v = self.linear(x, attn.v_proj).view(1, self.B, -1, self.hd).transpose(1, 2)
        if self.fused:
            q = _fused.rope(q, self.cos, self.sin, q.contiguous().stride())
            k = _fused.rope(k, self.cos, self.sin, k.contiguous().stride())
        else:
            q, k = apply_rotary_pos_emb(q, k, self.cos, self.sin)
        for b in range(self.B):
            self.qb[i][b].copy_(q[:, :, b:b + 1])
            self.kb[i][b].copy_(k[:, :, b:b + 1])
            self.vb[i][b].copy_(v[:, :, b:b + 1])
        if self.staged:
            # the same elementwise steps as dotc/shadow.attend_f32 for the new token: float16 -> float32 (exact),
            # kv heads repeated to all heads, K times sf, query = q.to(float32) * sf (one multiply each)
            B, kvh, g, hd = self.B, k.shape[1], self.groups, self.hd
            st = self.stage[i]
            st[:, 0].view(B, kvh, g, hd).copy_(k[0].transpose(0, 1).unsqueeze(2).expand(B, kvh, g, hd))
            st[:, 0].mul_(self.sf)
            st[:, 1].view(B, kvh, g, hd).copy_(v[0].transpose(0, 1).unsqueeze(2).expand(B, kvh, g, hd))
            q32 = q.to(torch.float32) * self.sf
            for b in range(B):
                self.qf[i][b].copy_(q32[:, :, b:b + 1])

    def _post_attention(self, i):
        layer = self.layers[i]
        if self.staged:                 # float32 -> float16, as out.copy_(o.transpose(1, 2)) per stream
            self.attn_out[i].copy_(self.obuf[i].transpose(1, 2))
        a = self.attn_out[i].reshape(self.B, -1)
        a = self.linear(a, layer.self_attn.o_proj).view(self.B, 1, -1)
        mlp = layer.mlp
        if not self.fused:
            hidden = self.h[i] + a
            residual = hidden
            x, _ = self._norm_rows(layer.post_attention_layernorm, hidden)
            x = x.view(self.B, -1)
            y = self.linear(mlp.act_fn(self.linear(x, mlp.gate_proj)) * self.linear(x, mlp.up_proj), mlp.down_proj)
            self.h[i + 1] = residual + y.view(self.B, 1, -1)
            return
        x, residual = self._norm_rows(layer.post_attention_layernorm, a, self.h[i])
        x = x.view(self.B, -1)
        y = self.linear(_fused.silu_mul(self.linear(x, mlp.gate_proj), self.linear(x, mlp.up_proj)), mlp.down_proj)
        self._pending = (residual, y.view(self.B, 1, -1))

    def _segment(self, s):
        if s == 0:
            self._pending = None
            embeds = self.core.embed_tokens(self.ids)                 # [1, B, H]
            self.h[0] = embeds.view(self.B, 1, -1)
            self.cos, self.sin = self.core.rotary_emb(embeds, self.pos)
            self._pre_attention(0)
        elif s < self.L:
            self._post_attention(s - 1)
            self._pre_attention(s)
        else:
            self._post_attention(self.L - 1)
            if self._pending is not None:
                residual, mlp_out = self._pending
                self._pending = None
                hidden, self.h[self.L] = self._norm_rows(self.core.norm, mlp_out, residual)
            else:
                hidden, _ = self._norm_rows(self.core.norm, self.h[self.L])
            self.logits = self.linear(hidden.view(self.B, -1), self.model.lm_head)
            self.tok = self.logits.argmax(dim=-1, keepdim=True)        # [B, 1]

    def _attention(self, i, caches, shadows):
        attn = self.layers[i].self_attn
        if self.staged:
            for b, cache in enumerate(caches):
                k, v = cache.update(self.kb[i][b], self.vb[i][b], attn.layer_idx)
                sh = shadows[b]
                L = k.shape[2]
                ob = self.obuf[i][b:b + 1]
                if sh is not None and sh.n[i] == L - 1:
                    _shadow.attend_staged(sh, i, L, self.stage[i][b], self.qf[i][b], ob)
                elif sh is not None:           # first decode after the prompt: the whole shadow is filled
                    ob.copy_(_shadow.attend_f32(sh, i, self.qb[i][b], k, v, self.sf, self.groups))
                else:
                    o, _ = self.attn_fn(attn, self.qb[i][b], k, v, None, dropout=0.0, scaling=attn.scaling,
                                        sliding_window=attn.sliding_window, position_ids=self.pos[:, b:b + 1],
                                        use_cache=True)
                    ob.copy_(o.transpose(1, 2))       # float16 -> float32 -> float16 later: exact
            return
        for b, cache in enumerate(caches):
            k, v = cache.update(self.kb[i][b], self.vb[i][b], attn.layer_idx)
            sh = shadows[b]
            out = self.attn_out[i][b:b + 1]
            if sh is not None:
                _shadow.attend(sh, i, self.qb[i][b], k, v, out, self.sf, self.groups)
            else:
                o, _ = self.attn_fn(attn, self.qb[i][b], k, v, None, dropout=0.0, scaling=attn.scaling,
                                    sliding_window=attn.sliding_window, position_ids=self.pos[:, b:b + 1],
                                    use_cache=True)
                out.copy_(o)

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
            for _ in range(2):
                for s in range(self.L + 1):
                    self._segment(s)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graphs = []
        for s in range(self.L + 1):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                self._segment(s)
            graphs.append(g)
        torch.cuda.synchronize()
        self.graphs = graphs

    @torch.inference_mode()
    def run(self, caches, toks):
        """caches: B DynamicCaches (distinct requests); toks: B device tensors [1, 1] (each request's last token).
        Appends one position to every cache. Returns argmax tokens [B, 1] (overwritten by the next run)."""
        assert len(caches) == self.B and len({id(c) for c in caches}) == self.B
        self.ids.copy_(torch.cat([t.view(1, 1) for t in toks], dim=1))
        self.pos.copy_(torch.tensor([[c.get_seq_length() for c in caches]], dtype=torch.long), non_blocking=True)
        self._run_segment(0)
        shadows = [None] * self.B
        if self.seg1.shadow:
            shadows = [_shadow.get(c, self.L, self.heads, self.hd, c.get_seq_length() + 1, self.device)
                       for c in caches]
        for i in range(self.L - 1):
            self._attention(i, caches, shadows)
            self._run_segment(i + 1)
        self._attention(self.L - 1, caches, shadows)
        self._run_segment(self.L)
        return self.tok


@torch.inference_mode()
def check_bdecode(model, device, bd: BatchedDecode, steps=6, seed=0):
    """Bit-for-bit check against B separate plain transformers decodes (prompts of different lengths, several
    steps in a row): every logit row, every K/V. Returns (ok, note)."""
    from transformers import DynamicCache
    vocab = model.config.vocab_size
    g = torch.Generator().manual_seed(seed + 31)
    lens = [1, 37, 128, 200, 300, 450, 515, 700][: bd.B]
    refs, mine, toks = [], [], []
    for L in lens:
        ids = torch.randint(1, vocab, (L,), generator=g).tolist()
        cache, out = None, None
        for s in range(0, L, 128):
            out = model(input_ids=torch.tensor([ids[s:s + 128]], device=device), past_key_values=cache,
                        use_cache=True)
            cache = out.past_key_values
        refs.append(cache)
        mine.append(DynamicCache(ddp_cache_data=[(l.keys, l.values) for l in cache.layers]))
        toks.append(out.logits[:, -1, :].argmax(-1, keepdim=True))
    try:
        for step in range(steps):
            got = bd.run(mine, toks)
            for b in range(bd.B):
                out = model(input_ids=toks[b], past_key_values=refs[b], use_cache=True)
                refs[b] = out.past_key_values
                if not torch.equal(bd.logits[b], out.logits[0, -1]):
                    return False, f"B={bd.B}: logits of row {b} differ at step {step}"
                toks[b] = out.logits[:, -1, :].argmax(-1, keepdim=True)
                if int(got[b]) != int(toks[b]):
                    return False, f"B={bd.B}: token of row {b} differs at step {step}"
        for b in range(bd.B):
            for x, y in zip(mine[b].layers, refs[b].layers):
                if not (torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values)):
                    return False, f"B={bd.B}: cache of row {b} differs"
        return True, "ok"
    finally:
        for c in mine:
            _shadow.release(c)


@torch.inference_mode()
def build_bdecode(model, device, seg1, capture, pool=None, sizes=None, time_fn=None):
    """Batched decoders for B = 2..max_streams(), kept only if, on this machine, a whole batched decode matches B
    plain transformers decodes bit for bit (check_bdecode, for every B) and, on the GPU, a 4-stream pass is
    clearly faster than 4 single decodes (timed as soon as B = 2..4 are built, so a slow candidate costs little
    build time). time_fn(decoders) -> ({B: ms per pass}, ms per single decode). Returns (dict B -> decoder, status)."""
    import time as _t
    t0 = _t.time()
    sizes = sorted(sizes or range(2, max_streams() + 1))
    probe_at = 4 if 4 in sizes else sizes[-1]
    status = {"bdecode": False, "bdecode_note": "no row-exact multi-row product to try"}
    for name, lin in candidate_linears(device):
        out = {}
        try:
            for B in sizes:
                bd = BatchedDecode(model, device, B, seg1, linear=lin, capture=capture, pool=pool)
                ok, note = check_bdecode(model, device, bd, steps=4 if B <= 4 else 2)
                if not ok:
                    raise ValueError(f"{name}: {note}")
                out[B] = bd
                if B == probe_at and time_fn is not None:
                    t_pass, t_single = time_fn(out)
                    status["bdecode_ms"] = {k: round(v, 2) for k, v in t_pass.items()}
                    status["bdecode_single_ms"] = round(t_single, 2)
                    if t_pass[B] > 0.9 * B * t_single:
                        raise ValueError(f"{name}: exact but no faster ({B} streams: {t_pass[B]:.1f} ms vs "
                                         f"{B} x {t_single:.1f})")
            if time_fn is not None and len(out) > len(status.get("bdecode_ms", {})):
                t_pass, _ = time_fn(out)                  # all sizes, for the cost estimate
                status["bdecode_ms"] = {k: round(v, 2) for k, v in t_pass.items()}
            status.update(bdecode=True, bdecode_note="ok", bdecode_linear=name, bdecode_sizes=sizes,
                          bdecode_build_s=round(_t.time() - t0, 1))
            return out, status
        except Exception as e:
            status.update(bdecode=False, bdecode_note=repr(e)[:300])
            out.clear()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    status["bdecode_build_s"] = round(_t.time() - t0, 1)
    return {}, status
