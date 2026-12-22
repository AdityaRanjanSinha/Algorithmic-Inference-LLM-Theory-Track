"""Decode attention without rebuilding the float32 copy of the whole cache at every token (round 10).

What the oracle does for one decode token (transformers' sdpa path, then PyTorch's attention code; on a T4 the
fused attention kernels do not take grouped-query attention, so PyTorch uses its "math" fallback). Per layer:

    query  = q.to(float32) * sf                         sf = sqrt(scaling)
    K      = repeat_interleave(k_cache.to(float32), 6)   the whole cache: 2 kv heads -> 12 heads, float32
    V      = repeat_interleave(v_cache.to(float32), 6)
    attn   = softmax(query @ (K^T * sf))
    out    = (attn @ V).to(float16)

The three lines marked K, V and "K^T * sf" touch every cached token again at every step: about 29 KB per
token per layer of memory traffic, ~2 ms per decode at a context of 550 tokens on the T4 (the decode time grew
by 5.5 us per token of context in results/kernel_probe_log.txt). But they are element-by-element operations:
the float32 value of an old token never changes. So we keep, per request, a float32 copy of K^T*sf and V with
12 heads ("the shadow"), and at each step only add the new token's row. The matrix products and the softmax
then run on exactly the same numbers, with the same PyTorch calls, in the same layout (only the distance
between heads in memory differs, because the shadow has spare room for the next tokens).

Exactness, step by step:
  * float16 -> float32 is exact; copying is exact; x * sf is one IEEE multiply per element, the same one the
    oracle does (same scalar: sqrt of the same double, rounded to float the same way).
  * the shadow is stored in the layout PyTorch itself produces for K^T*sf (memory order [heads, tokens, dim]),
    so torch.matmul makes the same cuBLAS call (same sizes, same transposes, same leading dimension).
  * PyTorch's _safe_softmax is softmax followed by "rows that are all -inf become 0". A decode has no mask, so
    no score is -inf (float32 cannot overflow here) and that step changes nothing; we call softmax directly.
  * a bit-for-bit check at start-up (check_shadow in dotc/graphs.py) compares decodes with and without the
    shadow over many steps and contexts; any difference and the shadow stays off.

Memory: 12 heads x 128 x 4 bytes x 2 x 28 layers = 344 KB per token. A shadow lives only as long as its
request (released when the request finishes); a request that would exceed the budget simply uses the normal
path. Nothing is shared between requests or kept between timed runs.
"""
from __future__ import annotations

import os

import torch

EXTRA = 64                                  # spare rows (tokens) allocated beyond the current length
_LIVE = {"bytes": 0}                        # bytes of all live shadows
_BUDGET = {"bytes": 0}                      # set at graph build from the free GPU memory (machine property)
STATS = {"created": 0, "grown": 0, "refused": 0}   # counters for the report (not used by any decision)
ATTR = "_dotc_shadow"


def enabled() -> bool:
    return os.environ.get("DOTC_SHADOW", "1") != "0"


def set_budget(nbytes: float) -> None:
    _BUDGET["bytes"] = max(0, int(nbytes))


def live_bytes() -> int:
    return _LIVE["bytes"]


class DecodeShadow:
    __slots__ = ("KV", "K", "V", "n", "cap", "nbytes", "__weakref__")

    def __init__(self, layers: int, heads: int, hd: int, cap: int, device):
        # K and V of one layer side by side, so that one copy adds a new token to both (batched decode);
        # a [1, heads, L, hd] slice of K or V has the same strides as with separate tensors
        self.KV = torch.empty(layers, 2, heads, cap, hd, dtype=torch.float32, device=device)
        self.K = self.KV[:, 0]
        self.V = self.KV[:, 1]
        self.n = [0] * layers                 # tokens already in the shadow, per layer
        self.cap = cap
        self.nbytes = 2 * self.K.numel() * 4
        _LIVE["bytes"] += self.nbytes

    def free(self):
        if self.nbytes:
            _LIVE["bytes"] -= self.nbytes
            self.nbytes = 0
            self.KV = self.K = self.V = None

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass


def _round_up(x: int, m: int = 64) -> int:
    return (x + m - 1) // m * m


def _alloc(layers, heads, hd, cap, device, old: DecodeShadow | None):
    need = 2 * layers * heads * cap * hd * 4 - (old.nbytes if old is not None else 0)
    if _LIVE["bytes"] + need > _BUDGET["bytes"]:
        return None
    try:
        sh = DecodeShadow(layers, heads, hd, cap, device)
    except torch.OutOfMemoryError:
        return None
    STATS["grown" if old is not None else "created"] += 1
    if old is not None:                     # grow: copy what is there (exact), then drop the old buffers
        m = max(old.n)
        if m:
            sh.K[:, :, :m].copy_(old.K[:, :, :m])
            sh.V[:, :, :m].copy_(old.V[:, :, :m])
        sh.n = list(old.n)
        old.free()
    return sh


HINT = "_dotc_cap_hint"                     # final length of a request (prompt + outputs), set by the executor


def get(cache, layers: int, heads: int, hd: int, length: int, device):
    """The shadow attached to this request's cache, created or grown to hold `length` tokens; None if the
    budget does not allow it (the caller then uses the normal attention path). A new shadow is sized for the
    request's final length when the executor left that hint on the cache, so prompt chunks never re-allocate."""
    sh = getattr(cache, ATTR, False)
    if sh is None:                          # refused earlier for this cache: stay on the normal path
        return None
    if sh and sh.cap >= length:
        return sh
    cap = _round_up(max(length + EXTRA, int(length * 1.25), getattr(cache, HINT, 0)))
    new = _alloc(layers, heads, hd, cap, device, sh or None)
    if new is None:
        STATS["refused"] += 1
        if sh:
            sh.free()
    setattr(cache, ATTR, new)
    return new


def release(cache) -> None:
    """Free a finished request's shadow (its cache may live on for prefix reuse; the shadow is not needed)."""
    sh = getattr(cache, ATTR, None)
    if sh:
        sh.free()
    if sh is not None:
        setattr(cache, ATTR, None)


def attend_f32(sh: DecodeShadow, i: int, q, k, v, sf: float, groups: int):
    """Attention of one new token (q: [1, heads, 1, hd]) for layer i, before the final rounding: float32
    [1, heads, 1, hd]. k, v: the layer's float16 cache after this token was appended ([1, kv_heads, L, hd])."""
    _, kvh, L, hd = k.shape
    if sh.n[i] == L - 1:                    # add the new token only
        a, b = L - 1, L
    else:                                   # first decode of this request (or anything unexpected): all tokens
        a, b = 0, L
    n = b - a
    ks = sh.K[i:i + 1, :, a:b, :]
    ks.view(1, kvh, groups, n, hd).copy_(k[:, :, a:b, :].unsqueeze(2).expand(1, kvh, groups, n, hd))
    ks.mul_(sf)
    sh.V[i:i + 1, :, a:b, :].view(1, kvh, groups, n, hd).copy_(
        v[:, :, a:b, :].unsqueeze(2).expand(1, kvh, groups, n, hd))
    sh.n[i] = L
    query = q.to(torch.float32) * sf
    attn = torch.matmul(query, sh.K[i:i + 1, :, :L, :].transpose(-2, -1))
    attn = torch.softmax(attn, -1)
    return torch.matmul(attn, sh.V[i:i + 1, :, :L, :])


def attend(sh: DecodeShadow, i: int, q, k, v, out, sf: float, groups: int) -> None:
    """attend_f32, written into out ([1, 1, heads, hd], float16)."""
    o = attend_f32(sh, i, q, k, v, sf, groups)
    out.copy_(o.transpose(1, 2))       # float32 -> float16 rounding, the same conversion as .to(float16)


def attend_prefill(sh: DecodeShadow, i: int, q, k, v, mask, out, sf: float, groups: int) -> None:
    """Round 19: attention of a prompt chunk (q: [1, heads, n, hd], n > 1) on the shadow, the same operations
    PyTorch's math attention runs (aten _scaled_dot_product_attention_math, after sdpa() turned a boolean mask
    into 0 / -inf):
        query = q.to(float32) * sf;  attn = query @ (K^T * sf);  attn += mask;  attn = _safe_softmax(attn)
        out   = (attn @ V).to(float16)
    mask: what transformers hands to sdpa. None with n > 1 means is_causal=True, for which PyTorch builds
    ones(n, L).tril(). Only the chunk's new rows are added to the shadow (all rows if it is behind, e.g. after a
    copied prefix or an eager chunk). out: [1, n, heads, hd] float16 (the layout transformers returns)."""
    _, kvh, L, hd = k.shape
    n = q.shape[2]
    a = L - n if sh.n[i] == L - n else 0
    m = L - a
    sh.K[i:i + 1, :, a:L, :].view(1, kvh, groups, m, hd).copy_(k[:, :, a:L, :].unsqueeze(2).expand(1, kvh, groups, m, hd))
    sh.K[i:i + 1, :, a:L, :].mul_(sf)
    sh.V[i:i + 1, :, a:L, :].view(1, kvh, groups, m, hd).copy_(v[:, :, a:L, :].unsqueeze(2).expand(1, kvh, groups, m, hd))
    sh.n[i] = L
    query = q.to(torch.float32) * sf
    attn = torch.matmul(query, sh.K[i:i + 1, :, :L, :].transpose(-2, -1))
    if mask is None:
        mask = torch.ones(n, L, dtype=torch.bool, device=q.device).tril()
    if mask.dtype == torch.bool:
        mask = torch.zeros(mask.shape, dtype=q.dtype, device=q.device).masked_fill_(mask.logical_not(), float("-inf"))
    attn.add_(mask)
    attn = _SAFE_SOFTMAX(attn, -1)
    out.copy_(torch.matmul(attn, sh.V[i:i + 1, :, :L, :]).transpose(1, 2))


_SAFE_SOFTMAX = getattr(torch, "_safe_softmax", None) or (lambda x, d: torch.softmax(x, d))


def attend_staged(sh: DecodeShadow, i: int, L: int, row, query, o_out) -> None:
    """Batched decode (round 15): the new token's K*sf and V rows ([2, heads, hd] float32) and the scaled query
    ([1, heads, 1, hd] float32, the single-stream layout) were already computed for all streams inside the CUDA
    graph, with the same elementwise operations as attend_f32. Here: one copy into the shadow, then the same
    two products and softmax on the same numbers; o_out ([1, heads, 1, hd] float32) receives the result."""
    sh.KV[i, :, :, L - 1, :].copy_(row)
    sh.n[i] = L
    attn = torch.matmul(query, sh.K[i:i + 1, :, :L, :].transpose(-2, -1))
    attn = torch.softmax(attn, -1)
    torch.matmul(attn, sh.V[i:i + 1, :, :L, :], out=o_out)
