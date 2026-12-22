"""The production version of round 17's exact tensor-core product (round 18): same bits, faster.

Round 17 (results/splitk_probe*) proved on the T4 that dotc/tc_fast.py reproduces cuBLAS's 128-row products bit
for bit for q, o, gate, up, down and the output head, also over 2-6 chunks in one call, but at about half
cuBLAS's speed. This kernel computes exactly the same chains (HMMA.1688 steps over K in order, one float32
accumulator per output and slice; serial fp16 slice combine) with the usual speed techniques:
  - ldmatrix.x4: one instruction loads four 8x8 fp16 blocks from shared memory straight into the mma fragment
    layout (the same values round 17 loaded with 32-bit reads, so the same bits);
  - two shared-memory stages: the next K tile is stored while the current one is multiplied, one barrier per tile;
  - larger warp tiles (up to 64 x 64 outputs per warp: more multiplies per fragment load);
  - the running fp16 value between slices lives in the output itself (read, add, write by the same thread, as
    cuBLAS's serial split-K does), so it costs no registers.
Only the serial rule (mode 0 of tc_fast) is built: k and v (12-slice reduce, not matched) stay on cuBLAS.

bflag (as in tc_fast): bit 0 = bias in the last slice (else the first); bit 1 = (acc + b) + y (else (acc + y) + b).
q uses bflag 3 (bias in the last slice), the others have no bias. On the CPU (HOST_EMU) the same source runs warp by
warp with ldmatrix and mma stand-ins; tests check it bit for bit against tc_fast.
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

BK = 32
CONFIGS = [  # (BM, BN, WM, WN): BM rows of x and BN rows of W per block
    (128, 128, 64, 64), (128, 128, 64, 32), (128, 128, 32, 64), (128, 128, 32, 32),
    (128, 64, 64, 32), (64, 128, 32, 64), (128, 64, 64, 64), (64, 128, 64, 64), (64, 64, 32, 32),
    (128, 64, 32, 32), (64, 128, 32, 32),
]  # two stages of (BM + BN) rows x 80 bytes must fit the 48 KB of static shared memory
TUNE_FILE = Path(__file__).with_name("tc_prefill_tune.json")
PLAN_FILE = Path(__file__).with_name("tc_fast_plan.json")

SOURCE = r"""
#define BK 32
#define MI (WM / 16)
#define NI (WN / 8)
#define WARPS_N (BN / WN)
#define NT ((BM / WM) * (BN / WN) * 32)
#define LDS (BK + 8)                     /* halves per shared row (80 bytes): ldmatrix rows hit distinct banks */
#define VROW (BK / 8)
#define NVEC ((BM + BN) * VROW)
#define VPT ((NVEC + NT - 1) / NT)
#define STAGE ((BM + BN) * LDS)          /* halves per stage: x rows then W rows */

#ifdef HOST_EMU
  #include <cstring>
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

// stage layout: rows 0..BM-1 = x tile, rows BM..BM+BN-1 = W tile, each LDS halves
DEV void sstore(int tid, const v4* regs, u16* st) {
  #pragma unroll
  for (int i = 0; i < VPT; i++) {
    const int v = tid + i * NT;
    if (v >= NVEC) continue;
    *(v4*)(st + (v / VROW) * LDS + (v % VROW) * 8) = regs[i];
  }
}

// row (in the stage) and column whose 16 bytes this lane hands to ldmatrix.x4, for K sub-step kk (16 wide)
//   A, x rows of 16-row tile mi: matrices (rows 0-7, k 0-7), (rows 8-15, k 0-7), (rows 0-7, k 8-15), (rows 8-15, k 8-15)
//      -> regs a01(ks0), a23(ks0), a01(ks1), a23(ks1)
//   B, W rows of 8-row tiles ni, ni+1: (ni, k 0-7), (ni, k 8-15), (ni+1, k 0-7), (ni+1, k 8-15)
//      -> regs b01(ni, ks0), b01(ni, ks1), b01(ni+1, ks0), b01(ni+1, ks1)
DEV int a_row(int lane, int warp, int mi) { const int q = lane >> 3; return (warp / WARPS_N) * WM + mi * 16 + (lane & 7) + (q & 1) * 8; }
DEV int a_col(int lane, int kk) { return kk * 16 + ((lane >> 3) >> 1) * 8; }
DEV int b_row(int lane, int warp, int ni) { const int q = lane >> 3; return BM + (warp % WARPS_N) * WN + (ni + (q >> 1)) * 8 + (lane & 7); }
DEV int b_col(int lane, int kk) { return kk * 16 + ((lane >> 3) & 1) * 8; }

// end of slice s: y (the output, fp16) = fp16(acc [+ b]) or fp16(acc + y [+ b]); zero acc
DEV void slice_end(int lane, int warp, int m0, int n0, float* acc, const u16* RESTRICT bias, u16* RESTRICT Y, int M,
                   int N, int has_bias, int s, int last, int bflag) {
  const int g = lane >> 2, t = lane & 3, wm = warp / WARPS_N, wn = warp % WARPS_N;
  const int here = has_bias && ((bflag & 1) ? last : (s == 0));
  #pragma unroll
  for (int mi = 0; mi < MI; mi++)
  #pragma unroll
  for (int ni = 0; ni < NI; ni++)
  #pragma unroll
  for (int h = 0; h < 2; h++) {
    const int m = m0 + wm * WM + mi * 16 + g + 8 * h, n = n0 + wn * WN + ni * 8 + 2 * t;
    float* a = acc + (mi * NI + ni) * 4 + 2 * h;
    if (m < M) {
      u16* p = Y + (size_t)m * N + n;
      float v[2];
      for (int j = 0; j < 2; j++) {
        const float b = here ? h2f(bias[n + j]) : 0.0f;
        if (s == 0) v[j] = here ? a[j] + b : a[j];
        else {
          const float y = h2f(p[j]);
          if (!here) v[j] = a[j] + y;
          else v[j] = (bflag & 2) ? (a[j] + b) + y : (a[j] + y) + b;
        }
      }
      const u32 pk = (u32)f2h(v[0]) | ((u32)f2h(v[1]) << 16);
#ifdef HOST_EMU
      std::memcpy(p, &pk, 4);
#else
      *(u32*)p = pk;
#endif
    }
    a[0] = 0.0f; a[1] = 0.0f;
  }
}

#ifdef HOST_EMU
static void ldsm_host(const u16* st, const int* row, const int* col, u32 out[32][4]) {
  for (int lane = 0; lane < 32; lane++)
    for (int q = 0; q < 4; q++) {
      const int src = q * 8 + (lane >> 2);
      std::memcpy(&out[lane][q], st + row[src] * LDS + col[src] + 2 * (lane & 3), 4);
    }
}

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
                         int bflag, int has_bias) {
  static u16 sm[2 * STAGE];
  static float acc[NT][MI * NI * 4];
  static v4 regs[NT][VPT];
  const int KT = K / BK, TPS = slice_k / BK;
  for (int by = 0; by < (M + BM - 1) / BM; by++)
  for (int bx = 0; bx < N / BN; bx++) {
    const int m0 = by * BM, n0 = bx * BN;
    for (int tid = 0; tid < NT; tid++) for (int i = 0; i < MI * NI * 4; i++) acc[tid][i] = 0.0f;
    for (int tid = 0; tid < NT; tid++) { gload(tid, m0, n0, 0, X, W, M, N, K, regs[tid]); sstore(tid, regs[tid], sm); }
    for (int kt = 0; kt < KT; kt++) {
      const u16* st = sm + (kt & 1) * STAGE;
      if (kt + 1 < KT) for (int tid = 0; tid < NT; tid++) gload(tid, m0, n0, (kt + 1) * BK, X, W, M, N, K, regs[tid]);
      for (int warp = 0; warp < NT / 32; warp++)
        for (int kk = 0; kk < BK / 16; kk++) {
          static u32 A[MI][32][4], B[NI / 2][32][4];
          int row[32], col[32];
          for (int mi = 0; mi < MI; mi++) {
            for (int l = 0; l < 32; l++) { row[l] = a_row(l, warp, mi); col[l] = a_col(l, kk); }
            ldsm_host(st, row, col, A[mi]);
          }
          for (int np = 0; np < NI / 2; np++) {
            for (int l = 0; l < 32; l++) { row[l] = b_row(l, warp, 2 * np); col[l] = b_col(l, kk); }
            ldsm_host(st, row, col, B[np]);
          }
          for (int ks = 0; ks < 2; ks++)
            for (int mi = 0; mi < MI; mi++)
              for (int ni = 0; ni < NI; ni++) {
                u32 fa[32], fb[32], fc[32];
                float* p[32];
                for (int l = 0; l < 32; l++) {
                  fa[l] = A[mi][l][2 * ks]; fb[l] = A[mi][l][2 * ks + 1]; fc[l] = B[ni / 2][l][(ni & 1) * 2 + ks];
                  p[l] = &acc[warp * 32 + l][(mi * NI + ni) * 4];
                }
                mma_host(fa, fb, fc, p);
              }
        }
      if (kt + 1 < KT) for (int tid = 0; tid < NT; tid++) sstore(tid, regs[tid], sm + ((kt + 1) & 1) * STAGE);
      if ((kt + 1) % TPS == 0 || kt + 1 == KT)
        for (int tid = 0; tid < NT; tid++)
          slice_end(tid & 31, tid >> 5, m0, n0, acc[tid], bias, Y, M, N, has_bias, kt / TPS, kt + 1 == KT, bflag);
    }
  }
}
#else
DEV void ldsm_x4(const u16* p, u32* r) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

extern "C" __global__ void __launch_bounds__(NT) tc_prefill(const u16* RESTRICT X, const u16* RESTRICT W,
    const u16* RESTRICT bias, u16* RESTRICT Y, int M, int N, int K, int slice_k, int bflag, int has_bias) {
  __shared__ __align__(16) u16 sm[2 * STAGE];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
  const int KT = K / BK, TPS = slice_k / BK;
  float acc[MI * NI * 4];
  #pragma unroll
  for (int i = 0; i < MI * NI * 4; i++) acc[i] = 0.0f;
  v4 regs[VPT];
  gload(tid, m0, n0, 0, X, W, M, N, K, regs);
  sstore(tid, regs, sm);
  __syncthreads();
  for (int kt = 0; kt < KT; kt++) {
    const u16* st = sm + (kt & 1) * STAGE;
    if (kt + 1 < KT) gload(tid, m0, n0, (kt + 1) * BK, X, W, M, N, K, regs);
    #pragma unroll
    for (int kk = 0; kk < BK / 16; kk++) {
      u32 A[MI][4], B[NI / 2][4];
      #pragma unroll
      for (int mi = 0; mi < MI; mi++) ldsm_x4(st + a_row(lane, warp, mi) * LDS + a_col(lane, kk), A[mi]);
      #pragma unroll
      for (int np = 0; np < NI / 2; np++) ldsm_x4(st + b_row(lane, warp, 2 * np) * LDS + b_col(lane, kk), B[np]);
      #pragma unroll
      for (int ks = 0; ks < 2; ks++)
      #pragma unroll
      for (int mi = 0; mi < MI; mi++)
      #pragma unroll
      for (int ni = 0; ni < NI; ni++) {
        float* c = acc + (mi * NI + ni) * 4;
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(A[mi][2 * ks]), "r"(A[mi][2 * ks + 1]), "r"(B[ni / 2][(ni & 1) * 2 + ks]));
      }
    }
    if (kt + 1 < KT) sstore(tid, regs, sm + ((kt + 1) & 1) * STAGE);
    if ((kt + 1) % TPS == 0 || kt + 1 == KT)
      slice_end(lane, warp, m0, n0, acc, bias, Y, M, N, has_bias, kt / TPS, kt + 1 == KT, bflag);
    __syncthreads();
  }
}
#endif
"""


def defines(cfg):
    BM, BN, WM, WN = cfg
    return f"#define BM {BM}\n#define BN {BN}\n#define WM {WM}\n#define WN {WN}\n"


def threads(cfg):
    BM, BN, WM, WN = cfg
    return (BM // WM) * (BN // WN) * 32


def smem_bytes(cfg):
    return 2 * (cfg[0] + cfg[1]) * (BK + 8) * 2


def usable(cfg, N, K, slice_k):
    BM, BN, WM, WN = cfg
    return (N % BN == 0 and K % BK == 0 and slice_k % BK == 0 and 0 < slice_k <= K and WN % 16 == 0
            and smem_bytes(cfg) <= 48 * 1024)


_KERNELS = {}


def _kernel(cfg):
    k = _KERNELS.get(cfg)
    if k is None:
        from torch.cuda import _utils as cu
        from dotc.gemv_cuda import compile_cubin
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        cubin, _ = compile_cubin(defines(cfg) + SOURCE, f"{props.major}{props.minor}")
        k = cu._cuda_load_module(cubin, ["tc_prefill"])["tc_prefill"]
        _KERNELS[cfg] = k
    return k


def gemm(x, weight, bias, cfg, slice_k=None, bflag=0, out=None):
    """x [M, K] fp16 (16-byte aligned rows), weight [N, K] -> [M, N] fp16, row for row equal to cuBLAS's 128-row
    product when slice_k / bflag come from the round-17 plan."""
    M, K = x.shape
    N = weight.shape[0]
    sk = K if slice_k is None else slice_k
    assert x.is_contiguous() and weight.is_contiguous() and usable(cfg, N, K, sk)
    y = torch.empty(M, N, dtype=torch.float16, device=x.device) if out is None else out
    BM, BN, _, _ = cfg
    _kernel(cfg)(grid=(N // BN, (M + BM - 1) // BM, 1), block=(threads(cfg), 1, 1),
                 args=[x, weight, bias if bias is not None else weight, y, M, N, K, sk, int(bflag),
                       int(bias is not None)])
    return y


_HOST = {}


def _host_lib(cfg):
    lib = _HOST.get(cfg)
    if lib is None:
        d = Path(tempfile.mkdtemp(prefix="tc_prefill_"))
        (d / "k.cpp").write_text("#define HOST_EMU\n" + defines(cfg) + SOURCE)
        subprocess.run(["g++", "-O1", "-std=c++17", "-ffp-contract=off", "-fPIC", "-shared", str(d / "k.cpp"), "-o",
                        str(d / "k.so")], check=True, capture_output=True)
        lib = ctypes.CDLL(str(d / "k.so"))
        lib.run_host.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 6
        _HOST[cfg] = lib
    return lib


def gemm_host(x, W, bias, cfg, slice_k=None, bflag=0):
    M, K = x.shape
    N = W.shape[0]
    sk = K if slice_k is None else slice_k
    assert usable(cfg, N, K, sk)
    x = np.ascontiguousarray(x, dtype=np.float16)
    W = np.ascontiguousarray(W, dtype=np.float16)
    b = np.ascontiguousarray(bias, dtype=np.float16) if bias is not None else W
    y = np.zeros((M, N), dtype=np.float16)
    _host_lib(cfg).run_host(x.ctypes.data, W.ctypes.data, b.ctypes.data, y.ctypes.data, M, N, K, sk, int(bflag),
                            int(bias is not None))
    return y


def load_plan(path=PLAN_FILE):
    """{shape name: {slice_k, mode, bflag, verified, ...}} from the round-17 T4 probe; only verified serial rules."""
    try:
        plan = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return {nm: p for nm, p in plan.items() if p.get("verified") and p.get("mode") == 0}
