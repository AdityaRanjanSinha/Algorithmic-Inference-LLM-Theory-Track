"""Round 17: the fast split-K tensor-core kernel (dotc/tc_fast.py) on the CPU through g++.

The stand-in for the tensor-core instruction is the same in dotc/tc_gemm.py's host build, so the slice sums of the
round-16 probe kernel (one chain, out_f32) combined by tc_fast.combine are the exact expected bits: the fast
kernel's tiling, prefetch, slicing and combine modes must reproduce them bit for bit."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotc import gemv_cuda  # noqa: E402
from dotc import tc_fast as F  # noqa: E402
from dotc import tc_gemm as T  # noqa: E402

CHAIN = dict(ROLE=0, S=1, MODE=0, BK=8, LRED=0)


def expected(x, W, b, slice_k, mode, bflag):
    K = x.shape[1]
    parts = []
    for a in range(0, K, slice_k):
        e = min(K, a + slice_k)
        parts.append(torch.from_numpy(T.gemm_host(x[:, a:e], W[:, a:e], None, CHAIN, out_f32=True)))
    bt = torch.from_numpy(b.astype(np.float32)) if b is not None else None
    return F.combine(parts, bt, mode, bflag).numpy()


@pytest.mark.skipif(not gemv_cuda.host_available(), reason="g++ not available")
@pytest.mark.parametrize("cfg", [(64, 64, 32, 32), (128, 64, 64, 32), (64, 128, 32, 64)])
@pytest.mark.parametrize("M", [59, 130])
def test_fast_kernel_matches_slice_chains(cfg, M):
    N, K = 128, 256
    rng = np.random.default_rng(M + cfg[0])
    x = (rng.standard_normal((M, K)) * 4).astype(np.float16)
    W = rng.standard_normal((N, K)).astype(np.float16)
    b = rng.standard_normal(N).astype(np.float16)
    for slice_k in (256, 64, 96):
        for bias in (None, b):
            for mode, bflag in F.combos(bias is not None):
                y = F.gemm_host(x, W, bias, cfg, slice_k=slice_k, mode=mode, bflag=bflag)
                ref = expected(x, W, bias, slice_k, mode, bflag)
                assert np.array_equal(y.view(np.uint16), ref.view(np.uint16)), (cfg, M, slice_k, mode, bflag)


@pytest.mark.skipif(not gemv_cuda.host_available(), reason="g++ not available")
def test_combine_modes_differ():
    """Negative control: the modes are distinguishable on these inputs (else the probe could not tell them apart).
    Exception: pairs that differ only in where the bias enters a float32 sum ((acc + y) + b vs (acc + b) + y; bias
    at the start or the end of a reduce) differ by one float32 rounding the fp16 result almost never shows."""
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((32, 256)) * 4).astype(np.float16)
    W = rng.standard_normal((64, 256)).astype(np.float16)
    b = rng.standard_normal(64).astype(np.float16)
    outs = {c: expected(x, W, b, 64, *c).view(np.uint16) for c in F.combos(True)}
    keys = list(outs)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if {keys[i], keys[j]} in ({(0, 1), (0, 3)}, {(1, 0), (1, 2)}, {(2, 0), (2, 2)}):
                continue
            assert not np.array_equal(outs[keys[i]], outs[keys[j]]), (keys[i], keys[j])


def test_fast_kernel_compiles_for_t4():
    try:
        from torch.cuda import _utils as cu
        cu._get_gpu_rtc_library()
    except Exception as e:                      # pragma: no cover
        pytest.skip(f"NVRTC not loadable: {e}")
    for cfg in F.CONFIGS:
        cubin, log = gemv_cuda.compile_cubin(F.defines(cfg) + F.SOURCE, "75", verbose=True)
        assert len(cubin) > 1000 and "0 bytes spill stores" in log, (cfg, log[-400:])
