"""Round 16: the tensor-core order probe kernel (dotc/tc_gemm.py), run on the CPU through g++ with a stand-in for
the tensor-core instruction. Checks fragment indexing, row masking (partial chunks), both operand roles, every
accumulator split and the bias epilogue against numpy, to rounding tolerance. Whether a variant matches cuBLAS bit
for bit can only be seen on the T4 (tools/probe_tc_gemm.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotc import gemv_cuda  # noqa: E402
from dotc import tc_gemm as T  # noqa: E402


@pytest.mark.skipif(not gemv_cuda.host_available(), reason="g++ not available")
@pytest.mark.parametrize("M,N,K", [(59, 32, 64), (128, 16, 256), (5, 48, 128)])
def test_probe_kernel_indexing(M, N, K):
    rng = np.random.default_rng(M)
    x = rng.standard_normal((M, K)).astype(np.float16)
    W = (rng.standard_normal((N, K)) * 0.1).astype(np.float16)
    b = rng.standard_normal(N).astype(np.float16)
    ref = x.astype(np.float64) @ W.astype(np.float64).T
    vs = [v for v in T.variants() if T.usable(v, K)]
    for v in vs[::5] + [vs[-1]]:
        y = T.gemm_host(x, W, None, v, out_f32=True)
        assert np.abs(y - ref).max() < 1e-3 * np.abs(ref).max() + 1e-4, T.name(v)
        for epi in (0, 1):
            yb = T.gemm_host(x, W, b, v, epi=epi).astype(np.float64)
            assert np.abs(yb - (ref + b)).max() < 0.02 * (np.abs(ref).max() + 1), (T.name(v), epi)


def test_probe_kernel_compiles_for_t4():
    try:
        from torch.cuda import _utils as cu
        cu._get_gpu_rtc_library()
    except Exception as e:                      # pragma: no cover
        pytest.skip(f"NVRTC not loadable: {e}")
    for v in (T.variants()[0], T.variants()[-1]):
        cubin, log = gemv_cuda.compile_cubin(T.defines(v) + T.SOURCE, "75", verbose=True)
        assert len(cubin) > 1000 and "0 bytes spill stores" in log
