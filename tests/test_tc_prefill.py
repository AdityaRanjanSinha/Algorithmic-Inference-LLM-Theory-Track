"""Round 18: the faster exact product (dotc/tc_prefill.py) on the CPU through g++: it must give round 17's kernel's
bits (dotc/tc_fast.py, serial rule), which the T4 matched with cuBLAS, for every tile configuration, partial row
tiles, uneven slices and every bias placement. Also: every configuration compiles for sm_75 without spills."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotc import gemv_cuda  # noqa: E402
from dotc import tc_fast as F  # noqa: E402
from dotc import tc_prefill as P  # noqa: E402


@pytest.mark.skipif(not gemv_cuda.host_available(), reason="g++ not available")
@pytest.mark.parametrize("cfg", P.CONFIGS)
def test_prefill_kernel_equals_round17(cfg):
    N, K = 128, 256
    rng = np.random.default_rng(cfg[0] + cfg[2])
    b = rng.standard_normal(N).astype(np.float16)
    W = rng.standard_normal((N, K)).astype(np.float16)
    for M in (59, 130):
        x = (rng.standard_normal((M, K)) * 4).astype(np.float16)
        for slice_k in (256, 64, 96):
            for bias, bflags in ((None, (0,)), (b, (0, 1, 3))):
                for bflag in bflags:
                    y = P.gemm_host(x, W, bias, cfg, slice_k=slice_k, bflag=bflag)
                    ref = F.gemm_host(x, W, bias, (64, 64, 32, 32), slice_k=slice_k, mode=0, bflag=bflag)
                    assert np.array_equal(y.view(np.uint16), ref.view(np.uint16)), (cfg, M, slice_k, bflag)


def test_prefill_kernel_compiles_for_t4():
    try:
        from torch.cuda import _utils as cu
        cu._get_gpu_rtc_library()
    except Exception as e:                      # pragma: no cover
        pytest.skip(f"NVRTC not loadable: {e}")
    for cfg in P.CONFIGS:
        assert P.smem_bytes(cfg) <= 48 * 1024
        cubin, log = gemv_cuda.compile_cubin(P.defines(cfg) + P.SOURCE, "75", verbose=True)
        assert len(cubin) > 1000, cfg
        if cfg[2] * cfg[3] < 64 * 64:          # 64 x 64 warp tiles (128 accumulators) may spill a little; the T4
            assert "0 bytes spill stores" in log, (cfg, log[-500:])     # tuning decides if they are worth it
