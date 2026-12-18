"""Merged ("fused") elementwise kernels that repeat PyTorch's arithmetic step for step, so the bits do not change.

Why (round 9, T4 profile in results/kernel_probe.json): a decode at context ~600 takes ~20.9 ms. 14.6 ms is the
weight matrix-vector products, already at ~95% of the T4's real memory speed. About 4.3 ms is ~1,300 tiny
elementwise kernels (casts, squares, scalings, rotary pieces), each paying a few microseconds of GPU overhead
whatever its size. Merging the small steps of one formula into one kernel removes that overhead.

The rule that keeps the output exact: a merged kernel performs the SAME IEEE operations, in the SAME order, with
the SAME rounding points as the separate PyTorch kernels. Concretely:
  * every half-precision op in PyTorch's CUDA kernels is computed in float32 and rounded to half (round to
    nearest even) when it is stored; the merged kernel converts to float32, does the op, rounds to half at the
    same places;
  * a product of two halves is exact in float32 (11 + 11 bits < 24), so products round only once, as in PyTorch;
  * nothing is contracted into fused multiply-adds (enable_fp_fusion=False), because PyTorch's separate kernels
    round after every op;
  * anything that is not a plain IEEE op stays a PyTorch kernel: the mean of the squares (a reduction whose order
    we do not reproduce) and the reciprocal square root. The only non-IEEE function inside a merged kernel is
    exp() in SiLU, taken from the same CUDA math library (libdevice) PyTorch's kernel uses, and checked
    exhaustively below over all 65,536 half values.

Kernels (shapes for one request; rows = tokens in the forward):
  add_sq      s = half(a + b) (optional residual add) and sq = float(s)^2      -> PyTorch: var = sq.mean(-1)
  rms_post    out = half(w * half(float(s) * rsqrt(var + eps)))                 (Qwen2RMSNorm, after the mean)
  silu_mul    out = half(half(silu(g)) * u)                                     (Qwen2MLP between gate/up and down)
  rope        out = half(half(x * cos) + half(rotate_half(x) * sin))           (apply_rotary_pos_emb, q and k)

check_fused() compares every kernel with the eager PyTorch code bit for bit at build time (exhaustively for SiLU);
the model-level self-check in graphs.py then compares whole forwards with transformers. Any difference, or no
Triton, and the engine silently keeps the unmerged path. DOTC_FUSED=0 turns it off.
"""
from __future__ import annotations

import os

import torch

try:  # Triton ships with the CUDA builds of PyTorch on Linux (the Colab / judge setup)
    import triton
    import triton.language as tl
    try:
        from triton.language.extra import libdevice
    except Exception:                                   # older layout
        from triton.language.extra.cuda import libdevice  # type: ignore
    HAVE_TRITON = True
except Exception:                                       # pragma: no cover - CPU-only installs
    HAVE_TRITON = False

INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"
OPTS = {} if INTERPRET else {"enable_fp_fusion": False}


def enabled(device) -> bool:
    if os.environ.get("DOTC_FUSED", "1") == "0" or not HAVE_TRITON:
        return False
    return str(device).startswith("cuda") or INTERPRET


if HAVE_TRITON:
    @triton.jit
    def _add_sq_kernel(a_ptr, b_ptr, s_ptr, sq_ptr, H, HAS_B: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = offs < H
        a = tl.load(a_ptr + row * H + offs, mask=m, other=0.0)
        if HAS_B:
            b = tl.load(b_ptr + row * H + offs, mask=m, other=0.0)
            s = (a.to(tl.float32) + b.to(tl.float32)).to(tl.float16)
            tl.store(s_ptr + row * H + offs, s, mask=m)
        else:
            s = a
        x = s.to(tl.float32)
        tl.store(sq_ptr + row * H + offs, x * x, mask=m)

    @triton.jit
    def _rms_post_kernel(s_ptr, r_ptr, w_ptr, out_ptr, H, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = offs < H
        x = tl.load(s_ptr + row * H + offs, mask=m, other=0.0).to(tl.float32)
        r = tl.load(r_ptr + row)
        h = (x * r).to(tl.float16)
        w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * H + offs, (w * h.to(tl.float32)).to(tl.float16), mask=m)

    @triton.jit
    def _silu_mul_kernel(g_ptr, u_ptr, out_ptr, N, BLOCK: tl.constexpr, LIBDEVICE: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
        if LIBDEVICE:                       # CUDA's expf, the function PyTorch's silu kernel calls (::exp)
            e = libdevice.exp(-g)
        else:                               # CPU interpreter (tests only)
            e = tl.exp(-g)
        sg = tl.math.div_rn(g, 1.0 + e).to(tl.float16)                     # PyTorch: x / (1 + ::exp(-x))
        u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, (sg.to(tl.float32) * u).to(tl.float16), mask=m)

    @triton.jit
    def _rope_kernel(x_ptr, cos_ptr, sin_ptr, out_ptr, sxh, sxt, soh, sot, sod,
                     D: tl.constexpr, HALF: tl.constexpr):
        h = tl.program_id(0)
        t = tl.program_id(1)
        j = tl.arange(0, D)
        base = x_ptr + h * sxh + t * sxt
        x = tl.load(base + j).to(tl.float32)
        jr = tl.where(j < HALF, j + HALF, j - HALF)
        xr = tl.load(base + jr).to(tl.float32)
        rot = tl.where(j < HALF, -xr, xr)                   # rotate_half: cat(-x2, x1); negation is exact
        c = tl.load(cos_ptr + t * D + j).to(tl.float32)
        s = tl.load(sin_ptr + t * D + j).to(tl.float32)
        a = (x * c).to(tl.float16)                          # q * cos            (rounded to half)
        b = (rot * s).to(tl.float16)                        # rotate_half(q)*sin (rounded to half)
        tl.store(out_ptr + h * soh + t * sot + j * sod, (a.to(tl.float32) + b.to(tl.float32)).to(tl.float16))


def _block(H):
    return 1024 if H > 512 else triton.next_power_of_2(max(H, 16))


def add_sq(a, b=None):
    """(s, sq): s = a + b rounded to half (or a itself), sq = float(s) ** 2 as float32 (same as s.float().pow(2))."""
    H = a.shape[-1]
    rows = a.numel() // H
    s = torch.empty_like(a) if b is not None else a
    sq = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    BLOCK = _block(H)
    _add_sq_kernel[(rows, triton.cdiv(H, BLOCK))](a, b if b is not None else a, s, sq, H,
                                                  HAS_B=b is not None, BLOCK=BLOCK, **OPTS)
    return s, sq


def rms_norm(x, weight, eps, residual=None):
    """Qwen2RMSNorm(x) (x = residual + x if residual is given). Returns (normed, x_after_add)."""
    s, sq = add_sq(x, residual)
    r = torch.rsqrt(sq.mean(-1, keepdim=True) + eps)      # the same PyTorch kernels as the eager norm
    out = torch.empty_like(s)
    H = s.shape[-1]
    BLOCK = _block(H)
    _rms_post_kernel[(s.numel() // H, triton.cdiv(H, BLOCK))](s, r, weight, out, H, BLOCK=BLOCK, **OPTS)
    return out, s


def silu_mul(g, u):
    if INTERPRET and not g.is_cuda:       # CPU tests: CPU PyTorch's exp is not CUDA's expf, so use eager here
        return torch.nn.functional.silu(g) * u
    out = torch.empty_like(g)
    N = g.numel()
    _silu_mul_kernel[(triton.cdiv(N, 1024),)](g, u, out, N, BLOCK=1024, LIBDEVICE=not INTERPRET, **OPTS)
    return out


def rope(x, cos, sin, out_stride):
    """apply_rotary_pos_emb for one of q / k: x is [1, heads, n, D] (any strides, last dim contiguous), cos/sin
    [1, n, D] contiguous. The output gets `out_stride` - the strides eager PyTorch would give it - so that the
    attention that follows sees exactly the same tensor layout."""
    _, nh, n, D = x.shape
    assert x.shape[0] == 1 and x.stride(-1) == 1 and cos.is_contiguous() and sin.is_contiguous()
    out = torch.empty_strided(x.shape, out_stride, dtype=x.dtype, device=x.device)
    _rope_kernel[(nh, n)](x, cos, sin, out, x.stride(1), x.stride(2), out.stride(1), out.stride(2), out.stride(3),
                          D=D, HALF=D // 2, **OPTS)
    return out


# ------------------------------------------------------------------------------------------- build-time check
@torch.inference_mode()
def check_fused(model, device, n_values=(1, 37, 128), seed=0) -> tuple[bool, str]:
    """Every merged kernel against the eager PyTorch code, bit for bit. Returns (ok, reason)."""
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    if next(model.parameters()).dtype != torch.float16:
        return False, "model is not float16"
    g = torch.Generator(device="cpu").manual_seed(seed)
    cfg = model.config
    H = cfg.hidden_size
    layer = model.model.layers[0]
    norm = layer.input_layernorm

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(torch.float16).to(device)

    # 1. SiLU part: exhaustive over all 65,536 half bit patterns (u = 1 makes out = half(silu(g)))
    allh = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.float16).to(device)
    ones = torch.ones_like(allh)
    ref = torch.nn.functional.silu(allh) * ones
    mine = silu_mul(allh, ones)
    same = (ref.view(torch.int16) == mine.view(torch.int16)) | (ref.isnan() & mine.isnan())
    if not bool(same.all()):
        return False, f"silu differs on {int((~same).sum())} of 65536 half values"
    # 2. SiLU * up on realistic and extreme values
    for scale in (0.5, 4.0, 60.0):
        gg, uu = rnd(256, cfg.intermediate_size, scale=scale), rnd(256, cfg.intermediate_size, scale=scale)
        if not torch.equal((torch.nn.functional.silu(gg) * uu).view(torch.int16), silu_mul(gg, uu).view(torch.int16)):
            return False, f"silu_mul differs (scale {scale})"
    # 3. RMSNorm with and without the residual add, several row counts and magnitudes
    for n in n_values:
        for scale in (0.02, 1.0, 30.0, 300.0):
            a, b = rnd(1, n, H, scale=scale), rnd(1, n, H, scale=scale)
            ref_s = a + b
            ref = norm(ref_s)
            mine, s = rms_norm(a, norm.weight, norm.variance_epsilon, residual=b)
            if not (torch.equal(ref_s.view(torch.int16), s.view(torch.int16))
                    and torch.equal(ref.view(torch.int16), mine.view(torch.int16))):
                return False, f"rms_norm with residual differs (n={n}, scale={scale})"
            mine2, _ = rms_norm(a, norm.weight, norm.variance_epsilon)
            if not torch.equal(norm(a).view(torch.int16), mine2.view(torch.int16)):
                return False, f"rms_norm differs (n={n}, scale={scale})"
    # 4. rotary embedding with the model's own cos/sin, q and k laid out exactly as in the attention module
    attn = layer.self_attn
    hd = attn.head_dim
    for n in n_values:
        pos = torch.randint(0, 900, (1, n), generator=g).sort().values.to(device)
        q_lin = rnd(1, n, cfg.num_attention_heads * hd, scale=2.0)
        k_lin = rnd(1, n, cfg.num_key_value_heads * hd, scale=2.0)
        q = q_lin.view(1, n, -1, hd).transpose(1, 2)
        k = k_lin.view(1, n, -1, hd).transpose(1, 2)
        cos, sin = model.model.rotary_emb(q_lin, pos)
        rq, rk = apply_rotary_pos_emb(q, k, cos, sin)
        mq, mk = rope(q, cos, sin, rq.stride()), rope(k, cos, sin, rk.stride())
        if not (torch.equal(rq.view(torch.int16), mq.view(torch.int16))
                and torch.equal(rk.view(torch.int16), mk.view(torch.int16)) and rq.stride() == mq.stride()):
            return False, f"rope differs (n={n})"
    return True, "ok"
