"""Exact tensor-core matrix products for prompt chunks: the order probe (round 16).

A 128-token chunk spends most of its time in cuBLAS matrix products (x [128, K] times W^T). cuBLAS picks its kernel
from the row count, which is why one product over several chunks changes the bits (round 12 probe). On the T4 those
kernels (turing_fp16_s1688gemm_fp16_*) are built on one tensor-core instruction, HMMA.1688: D(16x8, float32) =
A(16x8, fp16) x B(8x8, fp16) + C(16x8, float32). How the instruction adds inside is fixed by the hardware; what a
kernel chooses is only which 8-wide slices of K go into which accumulator, in which order, and how accumulators
are added at the end. So a kernel of our own that issues the same instruction (PTX mma.sync.m16n8k8) over the
same slices in the same order should give cuBLAS's bits, for any number of rows.

This file is the probe kernel: one warp per 16 x 8 output tile, no speed tricks, every choice a parameter:
  ROLE   0: x rows are the instruction's A operand (16 rows of x, 8 of W); 1: W rows are A (16 of W, 8 of x)
  S      accumulators (1, 2, 4); the K loop runs over 8-wide steps ks = 0 .. K/8-1, step ks goes to accumulator
  MODE   0: contiguous K blocks (tile t = ks*8 / BK, accumulator t / (tiles / S)), 1: tiles round-robin (t % S),
         2: inside every BK tile, its first 1/S of steps to accumulator 0, the next to 1, ...
  BK     the K-tile width for MODE (16, 32, 64, 128)
  LRED   accumulators added at the end: 0 left fold, 1 pairs at distance S/2 first, 2 neighbours first
  EPI    (run time) 0: fp16(acc + bias) in float32, 1: fp16(fp16(acc) + bias) (two roundings)
Accumulators start at zero. tools/probe_tc_gemm.py compares every variant with cuBLAS on the T4.

On the CPU (HOST_EMU, g++) the same source runs with a stand-in for the instruction (exact float64 dot product of
the 8 pairs plus C, rounded once), so tests/test_tc_gemm.py checks the fragment indexing, masking, roles and
epilogue against numpy (to rounding tolerance; the real instruction's internal rounding is not modelled).
"""
from __future__ import annotations

import ctypes
import itertools
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

SOURCE = r"""
#ifdef HOST_EMU
  #include <cstring>
  #include <cmath>
  #define DEV static inline
  typedef unsigned short u16;
  typedef unsigned int u32;
  static inline float h2f(u16 u) { _Float16 h; std::memcpy(&h, &u, 2); return (float)h; }
  static inline u16 f2h(float f) { _Float16 h = (_Float16)f; u16 u; std::memcpy(&u, &h, 2); return u; }
  #define RESTRICT
#else
  #define DEV __device__ __forceinline__
  typedef unsigned short u16;
  typedef unsigned int u32;
  DEV float h2f(u16 u) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(u)); return f; }
  DEV u16 f2h(float f) { u16 u; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(u) : "f"(f)); return u; }
  #define RESTRICT __restrict__
#endif

// two neighbouring fp16 values as one 32-bit register (lower index in the low half); zero outside the matrix
DEV u32 pair(const u16* RESTRICT p, int row, int rows, int K, int k) {
  if (row >= rows) return 0u;
  const u16* q = p + (size_t)row * K + k;
  return (u32)q[0] | ((u32)q[1] << 16);
}

// fragments of step ks for this lane (PTX ISA, mma.m16n8k8 .f16, A row-major, B column-major):
//   a01 = A[g][2t], A[g][2t+1]; a23 = A[g+8][2t], A[g+8][2t+1]; b01 = B[2t][g], B[2t+1][g]   (g = lane/4, t = lane%4)
DEV void load_frag(int lane, int ks, int r0, int c0, const u16* RESTRICT X, const u16* RESTRICT W, int M, int N, int K,
                   u32* a01, u32* a23, u32* b01) {
  const int g = lane >> 2, t = lane & 3, k = ks * 8 + 2 * t;
#if ROLE == 0
  // A = x rows r0.., B[k][n] = W[c0 + n][k]
  *a01 = pair(X, r0 + g, M, K, k);
  *a23 = pair(X, r0 + g + 8, M, K, k);
  *b01 = pair(W, c0 + g, N, K, k);
#else
  // A = W rows r0.., B[k][m] = x[c0 + m][k]
  *a01 = pair(W, r0 + g, N, K, k);
  *a23 = pair(W, r0 + g + 8, N, K, k);
  *b01 = pair(X, c0 + g, M, K, k);
#endif
}

DEV int acc_of(int ks, int K) {
#if S == 1
  return 0;
#else
  const int k = ks * 8, tiles = K / BK, t = k / BK;
  #if MODE == 0
    return t / (tiles / S);
  #elif MODE == 1
    return t % S;
  #else
    return (k % BK) / (BK / S);
  #endif
#endif
}

DEV float combine(const float* a) {      // a[s] for s = 0..S-1 (stride 4 in the caller's array)
#if S == 1
  return a[0];
#elif S == 2
  return a[0] + a[4];
#else
  #if LRED == 0
    return ((a[0] + a[4]) + a[8]) + a[12];
  #elif LRED == 1
    return (a[0] + a[8]) + (a[4] + a[12]);
  #else
    return (a[0] + a[4]) + (a[8] + a[12]);
  #endif
#endif
}

// lane's 4 outputs: D[g][2t], D[g][2t+1], D[g+8][2t], D[g+8][2t+1] of the 16 x 8 tile
DEV void store(int lane, int r0, int c0, const float* acc, const u16* RESTRICT bias, void* Y, int M, int N,
               int has_bias, int epi, int out_f32) {
  const int g = lane >> 2, t = lane & 3;
  for (int e = 0; e < 4; e++) {
    const int r = r0 + g + (e >= 2 ? 8 : 0), c = c0 + 2 * t + (e & 1);
#if ROLE == 0
    const int m = r, n = c;
#else
    const int m = c, n = r;
#endif
    if (m >= M || n >= N) continue;
    float v = combine(acc + e);
    if (out_f32) { ((float*)Y)[(size_t)m * N + n] = v; continue; }
    u16 y;
    if (!has_bias) y = f2h(v);
    else if (epi == 0) y = f2h(v + h2f(bias[n]));
    else y = f2h(h2f(f2h(v)) + h2f(bias[n]));
    ((u16*)Y)[(size_t)m * N + n] = y;
  }
}

DEV void tiles(int M, int N, int* tr, int* tc) {
#if ROLE == 0
  *tr = (M + 15) / 16; *tc = N / 8;
#else
  *tr = N / 16; *tc = (M + 7) / 8;
#endif
}

#ifdef HOST_EMU
// stand-in for the instruction: D = C + A B with each element's 8 products summed exactly, rounded once
static void mma_host(const u32 a01[32], const u32 a23[32], const u32 b01[32], float* acc[32]) {
  float A[16][8], B[8][8];
  for (int lane = 0; lane < 32; lane++) {
    const int g = lane >> 2, t = lane & 3;
    A[g][2 * t] = h2f(a01[lane] & 0xffff); A[g][2 * t + 1] = h2f(a01[lane] >> 16);
    A[g + 8][2 * t] = h2f(a23[lane] & 0xffff); A[g + 8][2 * t + 1] = h2f(a23[lane] >> 16);
    B[2 * t][g] = h2f(b01[lane] & 0xffff); B[2 * t + 1][g] = h2f(b01[lane] >> 16);
  }
  for (int lane = 0; lane < 32; lane++) {
    const int g = lane >> 2, t = lane & 3;
    for (int e = 0; e < 4; e++) {
      const int i = g + (e >= 2 ? 8 : 0), j = 2 * t + (e & 1);
      double s = acc[lane][e];
      for (int k = 0; k < 8; k++) s += (double)A[i][k] * (double)B[k][j];
      acc[lane][e] = (float)s;
    }
  }
}

extern "C" void run_host(const u16* X, const u16* W, const u16* bias, void* Y, int M, int N, int K, int has_bias,
                         int epi, int out_f32) {
  int tr, tc;
  tiles(M, N, &tr, &tc);
  static float acc[32][S * 4];
  u32 a01[32], a23[32], b01[32];
  for (int ti = 0; ti < tr; ti++)
    for (int tj = 0; tj < tc; tj++) {
      const int r0 = ti * 16, c0 = tj * 8;
      for (int lane = 0; lane < 32; lane++) for (int i = 0; i < S * 4; i++) acc[lane][i] = 0.0f;
      for (int ks = 0; ks < K / 8; ks++) {
        for (int lane = 0; lane < 32; lane++) load_frag(lane, ks, r0, c0, X, W, M, N, K, &a01[lane], &a23[lane], &b01[lane]);
        const int a = acc_of(ks, K);
        float* ptr[32];
        for (int lane = 0; lane < 32; lane++) ptr[lane] = &acc[lane][a * 4];
        mma_host(a01, a23, b01, ptr);
      }
      for (int lane = 0; lane < 32; lane++) store(lane, r0, c0, acc[lane], bias, Y, M, N, has_bias, epi, out_f32);
    }
}
#else
extern "C" __global__ void tc_gemm(const u16* RESTRICT X, const u16* RESTRICT W, const u16* RESTRICT bias, void* Y,
                                   int M, int N, int K, int has_bias, int epi, int out_f32) {
  int tr, tc;
  tiles(M, N, &tr, &tc);
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= tr * tc) return;              // whole warps only (blockDim is a multiple of 32)
  const int r0 = (warp / tc) * 16, c0 = (warp % tc) * 8;
  float acc[S * 4];
  #pragma unroll
  for (int i = 0; i < S * 4; i++) acc[i] = 0.0f;
  for (int ks = 0; ks < K / 8; ks++) {
    u32 a01, a23, b01;
    load_frag(lane, ks, r0, c0, X, W, M, N, K, &a01, &a23, &b01);
    const int a = acc_of(ks, K);
    #pragma unroll
    for (int s = 0; s < S; s++) {
      if (s != a) continue;
      asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                   : "+f"(acc[4 * s]), "+f"(acc[4 * s + 1]), "+f"(acc[4 * s + 2]), "+f"(acc[4 * s + 3])
                   : "r"(a01), "r"(a23), "r"(b01));
    }
  }
  store(lane, r0, c0, acc, bias, Y, M, N, has_bias, epi, out_f32);
}
#endif
"""


def variants():
    """Every order the probe tries: dicts of ROLE, S, MODE, BK, LRED."""
    out = []
    for role in (0, 1):
        out.append(dict(ROLE=role, S=1, MODE=0, BK=8, LRED=0))
        for S, mode, bk in itertools.product((2, 4), (0, 1, 2), (16, 32, 64, 128)):
            if mode == 2 and bk // 8 < S:
                continue
            for lred in ((0,) if S == 2 else (0, 1, 2)):
                out.append(dict(ROLE=role, S=S, MODE=mode, BK=bk, LRED=lred))
    return out


def name(v):
    return f"r{v['ROLE']}_s{v['S']}_m{v['MODE']}_bk{v['BK']}_l{v['LRED']}"


def defines(v):
    return "".join(f"#define {k} {v[k]}\n" for k in ("ROLE", "S", "MODE", "BK", "LRED"))


def usable(v, K):
    if v["S"] == 1:
        return True
    tiles = K // v["BK"]
    if K % v["BK"]:
        return False
    return not (v["MODE"] == 0 and tiles % v["S"])


_KERNELS = {}


def _kernel(v):
    key = name(v)
    k = _KERNELS.get(key)
    if k is None:
        from torch.cuda import _utils as cu
        from dotc.gemv_cuda import compile_cubin
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        cubin, _ = compile_cubin(defines(v) + SOURCE, f"{props.major}{props.minor}")
        k = cu._cuda_load_module(cubin, ["tc_gemm"])["tc_gemm"]
        _KERNELS[key] = k
    return k


def gemm(x, weight, bias, v, epi=0, out_f32=False):
    """x [M, K] fp16, weight [N, K] fp16 -> [M, N] (fp16, or the float32 sums before any bias with out_f32)."""
    M, K = x.shape
    N = weight.shape[0]
    assert x.is_contiguous() and weight.is_contiguous() and K % 8 == 0 and N % 16 == 0
    y = torch.empty(M, N, dtype=torch.float32 if out_f32 else torch.float16, device=x.device)
    tr, tc = ((M + 15) // 16, N // 8) if v["ROLE"] == 0 else (N // 16, (M + 7) // 8)
    warps = tr * tc
    _kernel(v)(grid=((warps + 3) // 4, 1, 1), block=(128, 1, 1),
               args=[x, weight, bias if bias is not None else weight, y, M, N, K, int(bias is not None), int(epi),
                     int(out_f32)])
    return y


_HOST = {}


def _host_lib(v):
    key = name(v)
    lib = _HOST.get(key)
    if lib is None:
        d = Path(tempfile.mkdtemp(prefix="tc_gemm_"))
        (d / "k.cpp").write_text("#define HOST_EMU\n" + defines(v) + SOURCE)
        subprocess.run(["g++", "-O1", "-std=c++17", "-ffp-contract=off", "-fPIC", "-shared", str(d / "k.cpp"), "-o",
                        str(d / "k.so")], check=True, capture_output=True)
        lib = ctypes.CDLL(str(d / "k.so"))
        lib.run_host.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 6
        _HOST[key] = lib
    return lib


def gemm_host(x, W, bias, v, epi=0, out_f32=False):
    M, K = x.shape
    N = W.shape[0]
    x = np.ascontiguousarray(x, dtype=np.float16)
    W = np.ascontiguousarray(W, dtype=np.float16)
    b = np.ascontiguousarray(bias, dtype=np.float16) if bias is not None else W
    y = np.zeros((M, N), dtype=np.float32 if out_f32 else np.float16)
    _host_lib(v).run_host(x.ctypes.data, W.ctypes.data, b.ctypes.data, y.ctypes.data, M, N, K, int(bias is not None),
                          int(epi), int(out_f32))
    return y
