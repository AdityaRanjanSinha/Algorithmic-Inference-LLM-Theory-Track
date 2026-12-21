"""Exact multi-row matrix-vector products in plain CUDA (round 14): the same summation orders as dotc/gemv.py,
written so that each thread reads the weights in wide, contiguous pieces.

Why: on the T4 the Triton kernel of round 13 is exact but 2-2.5x slower than cuBLAS per call (each step loads one
fp16 value per thread and Triton chooses the thread layout), so a batched pass of 2 streams cost more than two
single decodes. Here we choose the layout ourselves:

  * a thread owns G consecutive lanes of one output row (G = 8: one 16-byte load per step). With the "interleave"
    layout lane l reads positions j*L + l, so the G lanes of a thread are G neighbouring weights: one vector load
    gives the thread one product per lane, for every input row b;
  * each lane keeps its own float32 running sum, visiting j in loop order (and, for acc = "seg", one running sum per
    K segment, the segment sums added in order). fp16 x fp16 products are exact in float32, so fmaf(x, w, acc)
    rounds once, exactly like a multiply then an add;
  * after the loop the lane sums go to shared memory and one thread per (row, input row) adds them up in the
    family's order (left fold, or pairs at distance n/2 first), adds the bias in float32 and rounds once to fp16.

The arithmetic is the same, value for value, as the Triton kernel's (including the zero each sum starts from), so
every row still equals F.linear on that row alone. That is checked bit for bit on the T4 (tools/check_gemv.py and
the whole-decode check at graph build); a configuration that differs is never used.

The kernel is compiled at run time with the NVRTC library that ships with PyTorch (no CUDA headers needed: fp16 is
converted with two PTX instructions). The same source also compiles on the CPU with g++ (HOST_EMU), which runs
the two phases thread by thread: tests/test_gemv_cuda.py compares it with the numpy emulator of each family, so
the index arithmetic is checked here even without a GPU.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

COMBINE = {"seq": 0, "half": 1}

SOURCE = r"""
#ifdef HOST_EMU
  #include <cstring>
  #include <cmath>
  #define DEV static inline
  typedef unsigned short u16;
  static inline float h2f(u16 u) { _Float16 h; std::memcpy(&h, &u, 2); return (float)h; }
  static inline u16 f2h(float f) { _Float16 h = (_Float16)f; u16 u; std::memcpy(&u, &h, 2); return u; }
  #define FMA(a, b, c) std::fmaf(a, b, c)
  #define RESTRICT
#else
  #define DEV __device__ __forceinline__
  typedef unsigned short u16;
  DEV float h2f(u16 u) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(u)); return f; }
  DEV u16 f2h(float f) { u16 u; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(u) : "f"(f)); return u; }
  #define FMA(a, b, c) fmaf(a, b, c)
  #define RESTRICT __restrict__
#endif

// configuration (prepended as #defines): LANES, G (lanes per thread), SEGS, LRED (0 left fold, 1 halving),
// BB (input rows), UNR (steps loaded ahead), NT (threads per block)
#define TPR (LANES / G)                 // threads per output row
#define RB (NT / TPR)                   // output rows per block
#define PITCH (LANES + 1)               // shared-memory row of lane sums, padded against bank conflicts

DEV void loadG(u16* out, const u16* RESTRICT p) {
#ifdef HOST_EMU
  std::memcpy(out, p, sizeof(u16) * G);
#else
  #if G == 8
    uint4 v = *reinterpret_cast<const uint4*>(p);
    unsigned int w[4] = {v.x, v.y, v.z, v.w};
  #elif G == 4
    uint2 v = *reinterpret_cast<const uint2*>(p);
    unsigned int w[2] = {v.x, v.y};
  #elif G == 2
    unsigned int w[1] = {*reinterpret_cast<const unsigned int*>(p)};
  #endif
  #if G == 1
    out[0] = p[0];
  #else
    #pragma unroll
    for (int i = 0; i < G / 2; i++) { out[2 * i] = (u16)(w[i] & 0xffffu); out[2 * i + 1] = (u16)(w[i] >> 16); }
  #endif
#endif
}

// phase 1: thread (row n, part t) keeps the running sums of lanes t*G .. t*G+G-1 for every input row b
DEV void phase1(int bid, int tid, float* red, const u16* RESTRICT X, const u16* RESTRICT W, int N, int K) {
  const int rl = tid / TPR, t = tid % TPR;
  const int n = bid * RB + rl;
  float tot[BB][G];
  #pragma unroll
  for (int b = 0; b < BB; b++)
    #pragma unroll
    for (int g = 0; g < G; g++) tot[b][g] = 0.0f;
  if (n < N) {
    const int J = K / LANES, JS = J / SEGS;
    const u16* wrow = W + (size_t)n * K + t * G;
    const u16* xcol = X + t * G;
    for (int s = 0; s < SEGS; s++) {
      float acc[BB][G];
      #pragma unroll
      for (int b = 0; b < BB; b++)
        #pragma unroll
        for (int g = 0; g < G; g++) acc[b][g] = 0.0f;
      const int j1 = (s + 1) * JS;
      int j = s * JS;
      for (; j + UNR <= j1; j += UNR) {
        u16 wv[UNR][G];
        #pragma unroll
        for (int u = 0; u < UNR; u++) loadG(wv[u], wrow + (size_t)(j + u) * LANES);
        #pragma unroll
        for (int u = 0; u < UNR; u++) {
          #pragma unroll
          for (int b = 0; b < BB; b++) {
            u16 xv[G];
            loadG(xv, xcol + (size_t)b * K + (size_t)(j + u) * LANES);
            #pragma unroll
            for (int g = 0; g < G; g++) acc[b][g] = FMA(h2f(xv[g]), h2f(wv[u][g]), acc[b][g]);
          }
        }
      }
      for (; j < j1; j++) {
        u16 wv[G];
        loadG(wv, wrow + (size_t)j * LANES);
        #pragma unroll
        for (int b = 0; b < BB; b++) {
          u16 xv[G];
          loadG(xv, xcol + (size_t)b * K + (size_t)j * LANES);
          #pragma unroll
          for (int g = 0; g < G; g++) acc[b][g] = FMA(h2f(xv[g]), h2f(wv[g]), acc[b][g]);
        }
      }
      #pragma unroll
      for (int b = 0; b < BB; b++)
        #pragma unroll
        for (int g = 0; g < G; g++) tot[b][g] = (SEGS == 1) ? acc[b][g] : tot[b][g] + acc[b][g];
    }
  }
  #pragma unroll
  for (int b = 0; b < BB; b++)
    #pragma unroll
    for (int g = 0; g < G; g++) red[(rl * BB + b) * PITCH + t * G + g] = tot[b][g];
}

// phase 2: one thread per (row, input row) adds the lane sums in the family's order, + bias, one rounding
DEV void phase2(int bid, int tid, const float* red, const u16* RESTRICT bias, void* Y, int N, int has_bias,
                int out_f32) {
  for (int idx = tid; idx < RB * BB; idx += NT) {
    const int rl = idx / BB, b = idx % BB;
    const int n = bid * RB + rl;
    if (n >= N) continue;
    const float* v = red + idx * PITCH;
    float out;
#if LRED == 0
    out = 0.0f;
    for (int i = 0; i < LANES; i++) out = out + v[i];
#else
    float a[LANES];
    #pragma unroll
    for (int i = 0; i < LANES; i++) a[i] = v[i];
    // levels with constant trip counts (so the array stays in registers): lane i + lane i + h, h = L/2 .. 1
    #define HALVE(h) if (LANES >= 2 * (h)) { _Pragma("unroll") for (int i = 0; i < (h); i++) a[i] = a[i] + a[i + (h)]; }
    HALVE(16) HALVE(8) HALVE(4) HALVE(2) HALVE(1)
    #undef HALVE
    out = a[0];
#endif
    if (has_bias) out = out + h2f(bias[n]);
    if (out_f32) ((float*)Y)[(size_t)b * N + n] = out;
    else ((u16*)Y)[(size_t)b * N + n] = f2h(out);
  }
}

#ifdef HOST_EMU
extern "C" void run_host(const u16* X, const u16* W, const u16* bias, void* Y, int N, int K, int has_bias,
                         int out_f32) {
  static float red[RB * BB * PITCH];
  const int blocks = (N + RB - 1) / RB;
  for (int bid = 0; bid < blocks; bid++) {
    for (int tid = 0; tid < NT; tid++) phase1(bid, tid, red, X, W, N, K);
    for (int tid = 0; tid < NT; tid++) phase2(bid, tid, red, bias, Y, N, has_bias, out_f32);
  }
}
#else
extern "C" __global__ void __launch_bounds__(NT) gemv_rows(const u16* RESTRICT X, const u16* RESTRICT W,
    const u16* RESTRICT bias, void* Y, int N, int K, int has_bias, int out_f32) {
  extern __shared__ float red[];
  phase1(blockIdx.x, threadIdx.x, red, X, W, N, K);
  __syncthreads();
  phase2(blockIdx.x, threadIdx.x, red, bias, Y, N, has_bias, out_f32);
}
#endif
"""


def supported(P) -> bool:
    """Parameter sets this kernel implements: interleaved lanes, one value per lane per step, one running sum per
    lane (or per lane and K segment), lanes added by a left fold or by halving, all lanes in one warp."""
    return (P["layout"] == "interleave" and P["V"] == 1 and P["acc"] in ("one", "seg") and P["lred"] in COMBINE
            and P["L"] <= 32 and P["L"] & (P["L"] - 1) == 0)


def config_ok(P, K, B, G, NT, UNR) -> bool:
    L = P["L"]
    S = P.get("S", 1) if P["acc"] == "seg" else 1
    return (G in (1, 2, 4, 8) and G <= L and L % G == 0 and NT % (L // G) == 0 and NT % 32 == 0
            and K % (L * S) == 0 and UNR >= 1 and smem_bytes(P, B, G, NT) <= 48 * 1024 and B * G <= 64)


def smem_bytes(P, B, G, NT):
    L = P["L"]
    return (NT // (L // G)) * B * (L + 1) * 4


def defines(P, B, G, NT, UNR) -> str:
    S = P.get("S", 1) if P["acc"] == "seg" else 1
    return (f"#define LANES {P['L']}\n#define G {G}\n#define SEGS {S}\n#define LRED {COMBINE[P['lred']]}\n"
            f"#define BB {B}\n#define UNR {UNR}\n#define NT {NT}\n")


# ------------------------------------------------------------------------------------------------- GPU
_KERNELS = {}


def available() -> bool:
    from torch.cuda import _utils as cu
    return (torch.cuda.is_available() and hasattr(cu, "_cuda_load_module") and hasattr(cu, "_get_gpu_rtc_library")
            and os.environ.get("DOTC_GEMV_CUDA", "1") != "0")


def compile_cubin(src: str, cc: str, verbose=False):
    """NVRTC -> (cubin bytes, log). Uses the NVRTC library that ships with PyTorch; no CUDA headers needed."""
    from torch.cuda import _utils as cu
    lib = cu._get_gpu_rtc_library()
    opts = [f"--gpu-architecture=sm_{cc}", "-std=c++17", "-default-device"]
    if verbose:
        opts.append("--ptxas-options=-v")
    arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    prog = ctypes.c_void_p()
    if lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"gemv_rows.cu", 0, None, None) != 0:
        raise RuntimeError("nvrtcCreateProgram failed")
    try:
        res = lib.nvrtcCompileProgram(prog, len(opts), arr)
        n = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
        logbuf = ctypes.create_string_buffer(n.value)
        lib.nvrtcGetProgramLog(prog, logbuf)
        log = logbuf.value.decode(errors="replace")
        if res != 0:
            raise RuntimeError(f"NVRTC compile failed:\n{log}")
        lib.nvrtcGetCUBINSize(prog, ctypes.byref(n))
        cubin = ctypes.create_string_buffer(n.value)
        if lib.nvrtcGetCUBIN(prog, cubin) != 0:
            raise RuntimeError("nvrtcGetCUBIN failed")
        return cubin.raw, log
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


def _kernel(P, B, G, NT, UNR):
    key = (P["L"], P.get("S", 1) if P["acc"] == "seg" else 1, P["lred"], B, G, NT, UNR)
    k = _KERNELS.get(key)
    if k is None:
        from torch.cuda import _utils as cu
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        cubin, _ = compile_cubin(defines(P, B, G, NT, UNR) + SOURCE, f"{props.major}{props.minor}")
        k = cu._cuda_load_module(cubin, ["gemv_rows"])["gemv_rows"]
        _KERNELS[key] = k
    return k


def gemv(x, weight, bias, P, cfg, out_f32=False, out=None):
    """x [B, K] fp16, weight [N, K] fp16 -> [B, N] fp16 (out_f32: the float32 sums before the final rounding).
    cfg = (G, NT, UNR)."""
    B, K = x.shape
    N = weight.shape[0]
    G, NT, UNR = cfg
    assert x.is_contiguous() and weight.is_contiguous() and x.dtype == torch.float16
    assert x.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0
    if out is None:
        out = torch.empty(B, N, dtype=torch.float32 if out_f32 else torch.float16, device=x.device)
    k = _kernel(P, B, G, NT, UNR)
    RB = NT // (P["L"] // G)
    k(grid=((N + RB - 1) // RB, 1, 1), block=(NT, 1, 1),
      args=[x, weight, bias if bias is not None else weight, out, N, K, int(bias is not None), int(out_f32)],
      shared_mem=smem_bytes(P, B, G, NT))
    return out


# ------------------------------------------------------------------------------------------------- CPU
_HOST = {}


def host_available() -> bool:
    try:
        return subprocess.run(["g++", "--version"], capture_output=True).returncode == 0
    except OSError:
        return False


def _host_lib(P, B, G, NT, UNR):
    key = (P["L"], P.get("S", 1) if P["acc"] == "seg" else 1, P["lred"], B, G, NT, UNR)
    lib = _HOST.get(key)
    if lib is None:
        d = Path(tempfile.mkdtemp(prefix="gemv_cuda_"))
        src = d / "k.cpp"
        src.write_text("#define HOST_EMU\n" + defines(P, B, G, NT, UNR) + SOURCE)
        so = d / "k.so"
        subprocess.run(["g++", "-O1", "-std=c++17", "-ffp-contract=off", "-fPIC", "-shared", str(src), "-o", str(so)],
                       check=True, capture_output=True)
        lib = ctypes.CDLL(str(so))
        lib.run_host.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
        _HOST[key] = lib
    return lib


def gemv_host(x, W, bias, P, cfg, out_f32=False):
    """The CUDA source run on the CPU, thread by thread: x [B, K] fp16, W [N, K] fp16 numpy arrays."""
    G, NT, UNR = cfg
    B, K = x.shape
    N = W.shape[0]
    x = np.ascontiguousarray(x, dtype=np.float16)
    W = np.ascontiguousarray(W, dtype=np.float16)
    b = np.ascontiguousarray(bias, dtype=np.float16) if bias is not None else W
    y = np.empty((B, N), dtype=np.float32 if out_f32 else np.float16)
    _host_lib(P, B, G, NT, UNR).run_host(x.ctypes.data, W.ctypes.data, b.ctypes.data, y.ctypes.data, N, K,
                                         int(bias is not None), int(out_f32))
    return y
