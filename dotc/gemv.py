"""Exact multi-row matrix-vector products for batched decoding (round 13).

A decode multiplies one hidden-state row by each weight matrix, and cuBLAS does it with a matrix-vector kernel
whose summation order is fixed by how it splits each dot product over threads. tools/probe_gemv_order.py
recovers that order on the T4 and tools/gemv_family.py names it as a parameter set (lanes L, vector width V,
layout, running sums, how they are added up, how lanes are combined) and writes dotc/gemv_params.json.

This kernel computes y[b] = W x[b] (+ bias) for B rows at once, reading each weight once, with every row's
float32 additions in exactly that order:
  * products w * x of two fp16 numbers are exact in float32 (11-bit significands, 22-bit product), so a fused
    multiply-add equals a multiply then an add, and the only roundings are the additions, which we place;
  * running sums, the end-of-loop combination and the lane tree are written out as explicit adds on tensors
    (reshape + split / sums over a size-2 axis, whose one addition is the same in any operand order);
  * then + bias in float32 and one rounding to fp16 (the probe's saved outputs decide this model too).
Each projection uses its own parameter set, chosen by (N, K, bias). A shape without one falls back to B one-row
F.linear calls (exact, not faster). Whether all this matches cuBLAS is checked bit for bit at graph build
(dotc/bdecode.check_bdecode, whole decodes vs plain transformers); any difference keeps batched decoding off.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                       # pragma: no cover
    HAVE_TRITON = False

PARAMS_FILE = Path(__file__).with_name("gemv_params.json")
TUNE_FILE = Path(__file__).with_name("gemv_tune.json")     # {"N,K,BP": [block_n, num_warps]} measured on the T4
CUDA_TUNE_FILE = Path(__file__).with_name("gemv_cuda_tune.json")   # {"N,K,B": [G, threads, unroll]}: CUDA kernel
INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"
_COMB = {"seq": 0, "half": 1, "adj": 2}
# probe names (tools/probe_gemv_order.py) -> (N, K, bias) of Qwen2.5-1.5B; v_proj has k_proj's shape, up_proj
# gate_proj's (same shape, same cuBLAS call, same order)
_SHAPES = {"q_proj": (1536, 1536, True), "k_proj": (256, 1536, True), "o_proj": (1536, 1536, False),
           "gate_proj": (8960, 1536, False), "down_proj": (1536, 8960, False), "lm_head": (151936, 1536, False)}
_TABLE = {}
_TUNE = {}
_CUDA_TUNE = {}


def load_params(path=PARAMS_FILE):
    """{(N, K, bias): parameter set} from the fitted file (probe names map to Qwen2.5-1.5B shapes)."""
    if not Path(path).exists():
        return {}
    d = json.loads(Path(path).read_text())
    return {_SHAPES[name]: v["params"] for name, v in d.items() if name in _SHAPES}


def available() -> bool:
    if not HAVE_TRITON or os.environ.get("DOTC_GEMV", "1") == "0":
        return False
    if not _TABLE:
        _TABLE.update(load_params())
        if TUNE_FILE.exists():
            _TUNE.update({tuple(int(v) for v in k.split(",")): tuple(c) for k, c in json.loads(TUNE_FILE.read_text()).items()})
        if CUDA_TUNE_FILE.exists():
            load_cuda_tune(json.loads(CUDA_TUNE_FILE.read_text()))
    return bool(_TABLE)


def load_cuda_tune(d):
    """{"N,K,B": [G, threads, unroll]} -> the CUDA kernel (dotc/gemv_cuda.py) is used for those shapes and row
    counts (each entry was checked bit for bit on the T4 before it was written); DOTC_GEMV_CUDA=0 turns it off."""
    _CUDA_TUNE.clear()
    _CUDA_TUNE.update({tuple(int(v) for v in k.split(",")): tuple(c) for k, c in d.items()})


if HAVE_TRITON:
    @triton.jit
    def _split4(x, A: tl.constexpr, M: tl.constexpr):
        """x [A, M, 4] -> its four last-axis slices [A, M], exactly."""
        a, b = tl.split(tl.reshape(x, [A, M, 2, 2]))      # a = slots {0, 2}, b = slots {1, 3}
        e0, e2 = tl.split(a)
        e1, e3 = tl.split(b)
        return e0, e1, e2, e3

    @triton.jit
    def _combine3(x, A: tl.constexpr, M: tl.constexpr, N: tl.constexpr, HOW: tl.constexpr):
        """x [A, M, N] (N in 1, 2, 4, 8) -> [A, M]: the last axis added up in the order HOW: 0 left fold,
        1 pairs at distance N/2 first, 2 neighbours first."""
        if N == 1:
            out = tl.reshape(x, [A, M])
        elif N == 2:
            a, b = tl.split(x)
            out = a + b
        elif N == 4:
            e0, e1, e2, e3 = _split4(x, A, M)
            if HOW == 0:
                out = ((e0 + e1) + e2) + e3
            elif HOW == 1:
                out = (e0 + e2) + (e1 + e3)
            else:
                out = (e0 + e1) + (e2 + e3)
        else:
            lo, hi = tl.split(tl.reshape(x, [A, M, 4, 2]))     # lo = slots {0,2,4,6}, hi = {1,3,5,7}
            e0, e2, e4, e6 = _split4(lo, A, M)
            e1, e3, e5, e7 = _split4(hi, A, M)
            if HOW == 0:
                out = ((((((e0 + e1) + e2) + e3) + e4) + e5) + e6) + e7
            elif HOW == 1:
                out = ((e0 + e4) + (e2 + e6)) + ((e1 + e5) + (e3 + e7))
            else:
                out = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7))
        return out

    @triton.jit
    def _halve3(y, A: tl.constexpr, M: tl.constexpr, n: tl.constexpr, HOW: tl.constexpr):
        """[A, M, n] -> [A, M, n/2]: element i + element i + n/2 (HOW 1) or 2i + 2i+1 (HOW 2); one exact add."""
        if HOW == 1:
            out = tl.sum(tl.reshape(y, [A, M, 2, n // 2]), axis=2)
        else:
            out = tl.sum(tl.reshape(y, [A, M, n // 2, 2]), axis=3)
        return out

    @triton.jit
    def _tree3(y, A: tl.constexpr, M: tl.constexpr, L: tl.constexpr, HOW: tl.constexpr):
        """[A, M, L] (L a power of two up to 256) -> [A, M], combined level by level."""
        if L >= 256:
            y = _halve3(y, A, M, 256, HOW)
        if L >= 128:
            y = _halve3(y, A, M, 128, HOW)
        if L >= 64:
            y = _halve3(y, A, M, 64, HOW)
        if L >= 32:
            y = _halve3(y, A, M, 32, HOW)
        if L >= 16:
            y = _halve3(y, A, M, 16, HOW)
        if L >= 8:
            y = _halve3(y, A, M, 8, HOW)
        if L >= 4:
            y = _halve3(y, A, M, 4, HOW)
        if L >= 2:
            y = _halve3(y, A, M, 2, HOW)
        return tl.reshape(y, [A, M])

    @triton.jit
    def _fold3(y, L: tl.constexpr):
        """[A, M, L] -> [A, M]: left fold over the last axis, ((y0 + y1) + y2) + ... Each slice is taken with a
        masked sum (one value plus zeros: exact)."""
        idx = tl.arange(0, L)
        out = tl.sum(tl.where(idx[None, None, :] == 0, y, 0.0), axis=2)
        for i in tl.static_range(1, L):
            out = out + tl.sum(tl.where(idx[None, None, :] == i, y, 0.0), axis=2)
        return out

    @triton.jit
    def _gemv_kernel(x_ptr, w_ptr, b_ptr, y_ptr, N, K, B,
                     BP: tl.constexpr, BLOCK_N: tl.constexpr, L: tl.constexpr, V: tl.constexpr,
                     U: tl.constexpr, J: tl.constexpr, S: tl.constexpr, UNROLL: tl.constexpr,
                     BLOCKED: tl.constexpr, ACC: tl.constexpr,
                     VCOMB: tl.constexpr, UCOMB: tl.constexpr, LRED: tl.constexpr, WL: tl.constexpr,
                     WCOMB: tl.constexpr, HAS_BIAS: tl.constexpr, OUT_F32: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        bs = tl.arange(0, BP)
        bmask = bs < B
        lanes = tl.arange(0, L)
        us = tl.arange(0, U)
        vs = tl.arange(0, V)
        if ACC == 0:
            # one running sum per lane and segment (S = 1: one per lane), visiting (j, v) in loop order; the
            # segment sums are added in order
            JS: tl.constexpr = J // S
            lane = tl.zeros([BP, BLOCK_N, L], dtype=tl.float32)
            for s in range(0, S):
                seg = tl.zeros([BP, BLOCK_N, L], dtype=tl.float32)
                for j0 in range(s * JS, (s + 1) * JS, UNROLL):
                    for t in tl.static_range(UNROLL):          # loads of UNROLL iterations, added in order
                        for v in tl.static_range(V):
                            if BLOCKED:
                                k = lanes * (J * V) + (j0 + t) * V + v
                            else:
                                k = (j0 + t) * (L * V) + lanes * V + v
                            w = tl.load(w_ptr + rows[:, None] * K + k[None, :], mask=rmask[:, None], other=0.0)
                            xv = tl.load(x_ptr + bs[:, None] * K + k[None, :], mask=bmask[:, None], other=0.0)
                            seg = seg + xv.to(tl.float32)[:, None, :] * w.to(tl.float32)[None, :, :]
                if S == 1:
                    lane = seg
                else:
                    lane = lane + seg
        else:
            # one running sum per (j mod U, v); U = 1 for one sum per vector slot
            acc = tl.zeros([BP, BLOCK_N, L, U, V], dtype=tl.float32)
            for jj in range(0, J // U):
                j = jj * U + us                                                   # [U]
                if BLOCKED:
                    k = lanes[:, None, None] * (J * V) + j[None, :, None] * V + vs[None, None, :]
                else:
                    k = j[None, :, None] * (L * V) + lanes[:, None, None] * V + vs[None, None, :]
                w = tl.load(w_ptr + rows[:, None, None, None] * K + k[None, :, :, :],
                            mask=rmask[:, None, None, None], other=0.0)
                xv = tl.load(x_ptr + bs[:, None, None, None] * K + k[None, :, :, :],
                             mask=bmask[:, None, None, None], other=0.0)
                acc = acc + xv.to(tl.float32)[:, None, :, :, :] * w.to(tl.float32)[None, :, :, :, :]
            per_u = _combine3(tl.reshape(acc, [BP, BLOCK_N * L * U, V]), BP, BLOCK_N * L * U, V, VCOMB)
            lane = tl.reshape(_combine3(tl.reshape(per_u, [BP, BLOCK_N * L, U]), BP, BLOCK_N * L, U, UCOMB),
                              [BP, BLOCK_N, L])
        if LRED == 0:
            out = _fold3(lane, L)
        elif WL == L:
            out = _tree3(lane, BP, BLOCK_N, L, LRED)
        else:
            G: tl.constexpr = L // WL
            warps = tl.reshape(_tree3(tl.reshape(lane, [BP, BLOCK_N * G, WL]), BP, BLOCK_N * G, WL, LRED),
                               [BP, BLOCK_N, G])
            if WCOMB == 0:
                out = _combine3(warps, BP, BLOCK_N, G, 0)
            else:
                out = _tree3(warps, BP, BLOCK_N, G, WCOMB)
        if HAS_BIAS:
            bias = tl.load(b_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
            out = out + bias[None, :]
        if OUT_F32:                     # tests: the float32 sums before the final rounding
            tl.store(y_ptr + bs[:, None] * N + rows[None, :], out, mask=bmask[:, None] & rmask[None, :])
        else:
            tl.store(y_ptr + bs[:, None] * N + rows[None, :], out.to(tl.float16), mask=bmask[:, None] & rmask[None, :])


def _launch_args(P, K):
    L, V = P["L"], P["V"]
    U = P.get("U", 1) if P["acc"] == "uv" else 1
    acc = {"one": 0, "seg": 0, "v": 1, "uv": 1}[P["acc"]]
    J = K // (L * V)
    S = P.get("S", 1) if P["acc"] == "seg" else 1
    unroll = next(u for u in (4, 2, 1) if (J // S) % u == 0)
    return dict(L=L, V=V, U=U, J=J, S=S, UNROLL=unroll,
                BLOCKED=P["layout"] == "block", ACC=acc,
                VCOMB=_COMB[P.get("vcomb", "seq")], UCOMB=_COMB[P.get("ucomb", "seq")], LRED=_COMB[P["lred"]],
                WL=min(L, P.get("warp", 32)), WCOMB=_COMB[P.get("wcomb", "seq")])


def gemv(x, weight, bias, P, block_n=None, num_warps=4, out_f32=False):
    """x [B, K] fp16, weight [N, K] fp16 -> [B, N] fp16, each row in parameter set P's order (out_f32: the float32
    sums before the final rounding, for tests)."""
    B, K = x.shape
    N = weight.shape[0]
    assert x.is_contiguous() and weight.is_contiguous()
    if (P["lred"] == "seq" and P["L"] > 64) or (P.get("wcomb") == "seq" and P["L"] // P.get("warp", 32) > 8) \
            or (P["acc"] != "one" and max(P["V"], P.get("U", 1)) > 8):
        raise NotImplementedError(f"parameter set not supported by the kernel: {P}")
    args = _launch_args(P, K)
    BP = triton.next_power_of_2(max(B, 2))
    tuned = _TUNE.get((N, K, BP))
    if block_n is None and tuned is not None:
        block_n, num_warps = tuned
    bn = block_n or max(1, min(16, 2048 // (BP * args["L"] * args["U"] * args["V"])))
    bn = triton.next_power_of_2(bn)
    y = torch.empty(B, N, dtype=torch.float32 if out_f32 else torch.float16, device=x.device)
    grid = (triton.cdiv(N, bn),)
    kw = {} if INTERPRET else {"num_warps": num_warps}
    _gemv_kernel[grid](x, weight, bias if bias is not None else weight, y, N, K, B, BP=BP, BLOCK_N=bn,
                       HAS_BIAS=bias is not None, OUT_F32=out_f32, **args, **kw)
    return y


def linear(x, mod):
    """Row-exact multi-row F.linear for dotc/bdecode.BatchedDecode: the CUDA kernel where the T4 tuning chose it,
    else the Triton kernel for this shape, else B one-row products."""
    N, K = mod.weight.shape
    P = _TABLE.get((N, K, mod.bias is not None))
    if P is None:
        return torch.cat([F.linear(x[b:b + 1].view(1, 1, -1), mod.weight, mod.bias).view(1, -1)
                          for b in range(x.shape[0])], dim=0)
    x = x.contiguous()
    cfg = _CUDA_TUNE.get((N, K, x.shape[0]))
    if cfg is not None and x.is_cuda and x.data_ptr() % 16 == 0:
        from dotc import gemv_cuda
        if gemv_cuda.available() and gemv_cuda.supported(P):
            return gemv_cuda.gemv(x, mod.weight, mod.bias, P, cfg)
    return gemv(x, mod.weight, mod.bias, P)
