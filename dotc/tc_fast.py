"""A fast tensor-core product that copies cuBLAS's adding order, including its split-K slices (round 17).

Round 16 (results/tc_gemm_probe*) found that for a 128-row chunk cuBLAS's tensor-core kernels add each output's
K products as one chain of HMMA.1688 steps (8 products per step, steps in K order, one float32 accumulator), but
for some shapes they first cut K into slices: each slice is its own chain from zero, its result is rounded to fp16,
and the slices are combined. Seen on the T4 at 128 rows: q and o 2 slices of 768, down 5 of 1792 (the later slice
adds onto the fp16 result of the earlier one: overflow shows +inf, not NaN), k/v 12 slices of 128 (fp16 partial
results summed by a separate reduce kernel: NaN). gate/up and the output head: one chain.

This kernel computes the same chains for a whole tile of rows at once (shared-memory tiles, several warps, the
next tile loaded while the current one is multiplied) and combines the slices in registers, so no partial result
goes through global memory. Because every output's chain is the same whatever the number of rows, one call over
n x 128 rows gives, row for row, what n separate 128-row cuBLAS calls give: several chunks share one product.

Run-time choice of how slices are combined (`mode`, `bflag`), tested against cuBLAS by tools/probe_splitk.py:
  mode 0 (serial): y = fp16(acc_0 [+ b]); then y = fp16(acc_s + y [+ b]) for each later slice.
                   bflag bit 0: bias in the first (0) or the last (1) slice; bit 1 (only when the bias comes with
                   y): (acc + y) + b (0) or (acc + b) + y (1).
  mode 1 (reduce, fp16 partials): t = fp16(acc_0) + fp16(acc_1) + ... in float32, left to right; then
                   bflag 0: fp16(t + b), 1: fp16(fp16(t) + b), 2: t starts at b (b + fp16(acc_0) + ...).
  mode 2 (reduce, float32 partials): the same with acc_s not rounded.
One slice (slice_k = K) with mode 0 is the plain chain: fp16(acc + b), which round 16 found exact for gate and the
output head at 128 rows.

Compile-time tile: BM rows of x and BN rows of W per block, warp tile WM x WN, BK = 32. On the CPU (HOST_EMU) the
same source runs block by block and thread by thread with a stand-in for the instruction, so tests check the tile
indexing, the slicing and the combine modes against numpy.
"""
from __future__ import annotations

import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

BK = 32
CONFIGS = [  # (BM, BN, WM, WN)
    (64, 64, 32, 32), (128, 64, 32, 32), (64, 128, 32, 32), (128, 128, 32, 32),
    (128, 128, 64, 32), (128, 128, 32, 64), (128, 64, 64, 32), (64, 128, 32, 64),
]

SOURCE = r"""
#define BK 32
#define MI (WM / 16)
#define NI (WN / 8)
#define WARPS_N (BN / WN)
#define NT ((BM / WM) * (BN / WN) * 32)
#define LDS (BK + 8)                     /* halves per shared row: 80 bytes, fragment reads hit 32 banks */
#define VROW (BK / 8)                    /* 16-byte vectors per row of a tile */
#define NVEC ((BM + BN) * VROW)
#define VPT ((NVEC + NT - 1) / NT)

#ifdef HOST_EMU
  #include <cstring>
  #include <cmath>
  #define DEV static inline
  typedef unsigned short u16;
  typedef unsigned int u32;
  struct v4 { u32 x, y, z, w; };
  static inline float h2f(u16 u) { _Float16 h; std::memcpy(&h, &u, 2); return (float)h; }
  static inline u16 f2h(float f) { _Float16 h = (_Float16)f; u16 u; std::memcpy(&u, &h, 2); return u; }
  #define RESTRICT
#else
  #define DEV __device__ __forceinline__
  typedef unsigned short u16;
  typedef unsigned int u32;
  typedef uint4 v4;
  DEV float h2f(u16 u) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(u)); return f; }
  DEV u16 f2h(float f) { u16 u; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(u) : "f"(f)); return u; }
  #define RESTRICT __restrict__
#endif

DEV float r16(float v) { return h2f(f2h(v)); }

// vector v of this tile: x rows first (BM rows x VROW vectors), then W rows (BN x VROW)
DEV void gload(int tid, int m0, int n0, int k0, const u16* RESTRICT X, const u16* RESTRICT W, int M, int N, int K,
               v4* regs) {
  #pragma unroll
  for (int i = 0; i < VPT; i++) {
    const int v = tid + i * NT;
    v4 z; z.x = z.y = z.z = z.w = 0u;
    regs[i] = z;
    if (v >= NVEC) continue;
    if (v < BM * VROW) {
      const int r = v / VROW, c = (v % VROW) * 8;
      if (m0 + r < M) regs[i] = *(const v4*)(X + (size_t)(m0 + r) * K + k0 + c);
    } else {
      const int u = v - BM * VROW, r = u / VROW, c = (u % VROW) * 8;
      if (n0 + r < N) regs[i] = *(const v4*)(W + (size_t)(n0 + r) * K + k0 + c);
    }
  }
}

DEV void sstore(int tid, const v4* regs, u16* As, u16* Bs) {
  #pragma unroll
  for (int i = 0; i < VPT; i++) {
    const int v = tid + i * NT;
    if (v >= NVEC) continue;
    if (v < BM * VROW) *(v4*)(As + (v / VROW) * LDS + (v % VROW) * 8) = regs[i];
    else { const int u = v - BM * VROW; *(v4*)(Bs + (u / VROW) * LDS + (u % VROW) * 8) = regs[i]; }
  }
}

DEV u32 ld32(const u16* p) { u32 r;
#ifdef HOST_EMU
  std::memcpy(&r, p, 4);
#else
  r = *(const u32*)p;
#endif
  return r; }

// fragments of step ks (0 .. BK/8-1) for one lane: a01/a23 per 16-row x tile, b01 per 8-row W tile
DEV void frags(int lane, int warp, int ks, const u16* As, const u16* Bs, u32* a01, u32* a23, u32* b01) {
  const int g = lane >> 2, t = lane & 3, wm = warp / WARPS_N, wn = warp % WARPS_N, k = ks * 8 + 2 * t;
  #pragma unroll
  for (int mi = 0; mi < MI; mi++) {
    const int r = wm * WM + mi * 16 + g;
    a01[mi] = ld32(As + r * LDS + k);
    a23[mi] = ld32(As + (r + 8) * LDS + k);
  }
  #pragma unroll
  for (int ni = 0; ni < NI; ni++) b01[ni] = ld32(Bs + (wn * WN + ni * 8 + g) * LDS + k);
}

// end of slice s: fold this thread's accumulators into y (see the module notes), then zero them
DEV void slice_end(int lane, int warp, int n0, float* acc, float* y, const u16* RESTRICT bias, int has_bias, int s,
                   int last, int mode, int bflag) {
  const int t = lane & 3, wn = warp % WARPS_N;
  #pragma unroll
  for (int mi = 0; mi < MI; mi++)
  #pragma unroll
  for (int ni = 0; ni < NI; ni++)
  #pragma unroll
  for (int e = 0; e < 4; e++) {
    const int i = (mi * NI + ni) * 4 + e;
    const int n = n0 + wn * WN + ni * 8 + 2 * t + (e & 1);
    const float b = has_bias ? h2f(bias[n]) : 0.0f;
    const float a = acc[i];
    float v;
    if (mode == 0) {
      const int here = has_bias && ((bflag & 1) ? last : (s == 0));
      if (s == 0) v = here ? a + b : a;
      else if (!here) v = a + y[i];
      else v = (bflag & 2) ? (a + b) + y[i] : (a + y[i]) + b;
      y[i] = r16(v);
    } else {
      const float p = (mode == 1) ? r16(a) : a;
      if (s == 0) y[i] = (has_bias && bflag == 2) ? b + p : p;
      else y[i] = y[i] + p;
      if (last) {
        if (has_bias && bflag == 0) y[i] = r16(y[i] + b);
        else if (has_bias && bflag == 1) y[i] = r16(r16(y[i]) + b);
        else y[i] = r16(y[i]);
      }
    }
    acc[i] = 0.0f;
  }
}

DEV void store(int lane, int warp, int m0, int n0, const float* y, u16* RESTRICT Y, int M, int N) {
  const int g = lane >> 2, t = lane & 3, wm = warp / WARPS_N, wn = warp % WARPS_N;
  #pragma unroll
  for (int mi = 0; mi < MI; mi++)
  #pragma unroll
  for (int ni = 0; ni < NI; ni++)
  #pragma unroll
  for (int h = 0; h < 2; h++) {
    const int m = m0 + wm * WM + mi * 16 + g + 8 * h, n = n0 + wn * WN + ni * 8 + 2 * t;
    if (m >= M) continue;
    const int i = (mi * NI + ni) * 4 + 2 * h;
    const u32 pk = (u32)f2h(y[i]) | ((u32)f2h(y[i + 1]) << 16);
#ifdef HOST_EMU
    std::memcpy(Y + (size_t)m * N + n, &pk, 4);
#else
    *(u32*)(Y + (size_t)m * N + n) = pk;
#endif
  }
}

#ifdef HOST_EMU
// stand-in for mma.m16n8k8 on one warp: per lane fragments in, per lane 4 accumulators updated
static void mma_host(const u32* a01, const u32* a23, const u32* b01, float* const* acc) {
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

extern "C" void run_host(const u16* X, const u16* W, const u16* bias, u16* Y, int M, int N, int K, int slice_k,
                         int mode, int bflag, int has_bias) {
  static u16 As[BM * LDS], Bs[BN * LDS];
  static float acc[NT][MI * NI * 4], y[NT][MI * NI * 4];
  static v4 regs[NT][VPT];
  const int KT = K / BK, TPS = slice_k / BK;
  for (int by = 0; by < (M + BM - 1) / BM; by++)
  for (int bx = 0; bx < N / BN; bx++) {
    const int m0 = by * BM, n0 = bx * BN;
    for (int tid = 0; tid < NT; tid++) for (int i = 0; i < MI * NI * 4; i++) acc[tid][i] = y[tid][i] = 0.0f;
    for (int tid = 0; tid < NT; tid++) gload(tid, m0, n0, 0, X, W, M, N, K, regs[tid]);
    for (int kt = 0; kt < KT; kt++) {
      for (int tid = 0; tid < NT; tid++) sstore(tid, regs[tid], As, Bs);
      if (kt + 1 < KT) for (int tid = 0; tid < NT; tid++) gload(tid, m0, n0, (kt + 1) * BK, X, W, M, N, K, regs[tid]);
      for (int warp = 0; warp < NT / 32; warp++)
        for (int ks = 0; ks < BK / 8; ks++) {
          u32 a01[32][MI], a23[32][MI], b01[32][NI];
          for (int lane = 0; lane < 32; lane++) frags(lane, warp, ks, As, Bs, a01[lane], a23[lane], b01[lane]);
          for (int mi = 0; mi < MI; mi++)
            for (int ni = 0; ni < NI; ni++) {
              u32 fa[32], fb[32], fc[32];
              float* p[32];
              for (int lane = 0; lane < 32; lane++) {
                fa[lane] = a01[lane][mi]; fb[lane] = a23[lane][mi]; fc[lane] = b01[lane][ni];
                p[lane] = &acc[warp * 32 + lane][(mi * NI + ni) * 4];
              }
              mma_host(fa, fb, fc, p);
            }
        }
      if ((kt + 1) % TPS == 0 || kt + 1 == KT)
        for (int tid = 0; tid < NT; tid++)
          slice_end(tid & 31, tid >> 5, n0, acc[tid], y[tid], bias, has_bias, kt / TPS, kt + 1 == KT, mode, bflag);
    }
    for (int tid = 0; tid < NT; tid++) store(tid & 31, tid >> 5, m0, n0, y[tid], Y, M, N);
  }
}
#else
extern "C" __global__ void __launch_bounds__(NT) tc_fast(const u16* RESTRICT X, const u16* RESTRICT W,
    const u16* RESTRICT bias, u16* RESTRICT Y, int M, int N, int K, int slice_k, int mode, int bflag, int has_bias) {
  __shared__ __align__(16) u16 As[BM * LDS];
  __shared__ __align__(16) u16 Bs[BN * LDS];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
  const int KT = K / BK, TPS = slice_k / BK;
  float acc[MI * NI * 4], y[MI * NI * 4];
  #pragma unroll
  for (int i = 0; i < MI * NI * 4; i++) { acc[i] = 0.0f; y[i] = 0.0f; }
  v4 regs[VPT];
  gload(tid, m0, n0, 0, X, W, M, N, K, regs);
  for (int kt = 0; kt < KT; kt++) {
    sstore(tid, regs, As, Bs);
    __syncthreads();
    if (kt + 1 < KT) gload(tid, m0, n0, (kt + 1) * BK, X, W, M, N, K, regs);
    #pragma unroll
    for (int ks = 0; ks < BK / 8; ks++) {
      u32 a01[MI], a23[MI], b01[NI];
      frags(lane, warp, ks, As, Bs, a01, a23, b01);
      #pragma unroll
      for (int mi = 0; mi < MI; mi++)
      #pragma unroll
      for (int ni = 0; ni < NI; ni++) {
        float* c = acc + (mi * NI + ni) * 4;
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a01[mi]), "r"(a23[mi]), "r"(b01[ni]));
      }
    }
    __syncthreads();
    if ((kt + 1) % TPS == 0 || kt + 1 == KT)
      slice_end(lane, warp, n0, acc, y, bias, has_bias, kt / TPS, kt + 1 == KT, mode, bflag);
  }
  store(lane, warp, m0, n0, y, Y, M, N);
}
#endif
"""


def defines(cfg):
    BM, BN, WM, WN = cfg
    return f"#define BM {BM}\n#define BN {BN}\n#define WM {WM}\n#define WN {WN}\n"


def threads(cfg):
    BM, BN, WM, WN = cfg
    return (BM // WM) * (BN // WN) * 32


def usable(cfg, N, K, slice_k):
    BM, BN, WM, WN = cfg
    return N % BN == 0 and K % BK == 0 and slice_k % BK == 0 and 0 < slice_k <= K


_KERNELS = {}


def _kernel(cfg):
    k = _KERNELS.get(cfg)
    if k is None:
        from torch.cuda import _utils as cu
        from dotc.gemv_cuda import compile_cubin
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        cubin, _ = compile_cubin(defines(cfg) + SOURCE, f"{props.major}{props.minor}")
        k = cu._cuda_load_module(cubin, ["tc_fast"])["tc_fast"]
        _KERNELS[cfg] = k
    return k


def gemm(x, weight, bias, cfg, slice_k=None, mode=0, bflag=0, out=None):
    """x [M, K] fp16 (rows 16-byte aligned), weight [N, K] fp16 -> [M, N] fp16 in cuBLAS's 128-row adding order
    (slice_k, mode, bflag from tools/probe_splitk.py)."""
    M, K = x.shape
    N = weight.shape[0]
    sk = K if slice_k is None else slice_k
    assert x.is_contiguous() and weight.is_contiguous() and usable(cfg, N, K, sk)
    y = torch.empty(M, N, dtype=torch.float16, device=x.device) if out is None else out
    BM, BN, _, _ = cfg
    _kernel(cfg)(grid=(N // BN, (M + BM - 1) // BM, 1), block=(threads(cfg), 1, 1),
                 args=[x, weight, bias if bias is not None else weight, y, M, N, K, sk, int(mode), int(bflag),
                       int(bias is not None)])
    return y


_HOST = {}


def _host_lib(cfg):
    lib = _HOST.get(cfg)
    if lib is None:
        d = Path(tempfile.mkdtemp(prefix="tc_fast_"))
        (d / "k.cpp").write_text("#define HOST_EMU\n" + defines(cfg) + SOURCE)
        subprocess.run(["g++", "-O1", "-std=c++17", "-ffp-contract=off", "-fPIC", "-shared", str(d / "k.cpp"), "-o",
                        str(d / "k.so")], check=True, capture_output=True)
        lib = ctypes.CDLL(str(d / "k.so"))
        lib.run_host.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 7
        _HOST[cfg] = lib
    return lib


def gemm_host(x, W, bias, cfg, slice_k=None, mode=0, bflag=0):
    M, K = x.shape
    N = W.shape[0]
    sk = K if slice_k is None else slice_k
    assert usable(cfg, N, K, sk)
    x = np.ascontiguousarray(x, dtype=np.float16)
    W = np.ascontiguousarray(W, dtype=np.float16)
    b = np.ascontiguousarray(bias, dtype=np.float16) if bias is not None else W
    y = np.zeros((M, N), dtype=np.float16)
    _host_lib(cfg).run_host(x.ctypes.data, W.ctypes.data, b.ctypes.data, y.ctypes.data, M, N, K, sk, int(mode),
                            int(bflag), int(bias is not None))
    return y


def combine(parts, bias, mode, bflag):
    """The same combine rules on float32 slice sums (torch tensors [M, N]); used by the probe to test them against
    cuBLAS without this kernel, and by the tests as the reference. Returns fp16."""
    h = lambda t: t.half().float()  # noqa: E731
    b = bias.float() if bias is not None else None
    S = len(parts)
    if mode == 0:
        y = None
        for s, a in enumerate(parts):
            here = b is not None and ((bflag & 1) == 1 and s == S - 1 or (bflag & 1) == 0 and s == 0)
            if s == 0:
                v = a + b if here else a
            elif not here:
                v = a + y
            else:
                v = (a + b) + y if bflag & 2 else (a + y) + b
            y = h(v)
        return y.half()
    t = None
    for s, a in enumerate(parts):
        p = h(a) if mode == 1 else a
        if s == 0:
            t = b + p if (b is not None and bflag == 2) else p
        else:
            t = t + p
    if b is not None and bflag == 0:
        return (t + b).half()
    if b is not None and bflag == 1:
        return (h(t) + b).half()
    return t.half()


def combos(has_bias):
    """(mode, bflag) pairs worth telling apart."""
    if not has_bias:
        return [(0, 0), (1, 0), (2, 0)]
    return [(0, 0), (0, 1), (0, 3), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
