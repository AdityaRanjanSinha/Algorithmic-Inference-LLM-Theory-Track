"""Round 14: the CUDA multi-row decode kernel (dotc/gemv_cuda.py).

Without a GPU the same source is compiled with g++ (HOST_EMU) and run thread by thread, and compared with the
numpy emulator of each summation-order family on the float32 sums and on the fp16 outputs. A negative control
checks the comparison would notice a wrong order. Where PyTorch's NVRTC library loads, the kernel is also compiled
for the T4 (sm_75) to catch compile errors and register spills.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotc import gemv_cuda as gc  # noqa: E402
from tools.gemv_family import evaluate_params  # noqa: E402

PARAMS = {k: v["params"] for k, v in json.loads((ROOT / "dotc" / "gemv_params.json").read_text()).items()}
SHAPES = {"q_proj": (40, 1536), "k_proj": (24, 1536), "down_proj": (12, 8960), "lm_head": (50, 1536)}
CFGS = [(1, (8, 64, 2)), (3, (4, 64, 4)), (8, (8, 128, 1)), (5, (2, 32, 3)), (2, (1, 64, 2)), (7, (8, 32, 8))]

needs_gxx = pytest.mark.skipif(not gc.host_available(), reason="g++ not available")


def _bits(a):
    return a.view(np.uint32 if a.dtype == np.float32 else np.uint16)


@needs_gxx
@pytest.mark.parametrize("name", list(SHAPES))
def test_host_kernel_matches_family(name):
    P = PARAMS[name]
    N, K = SHAPES[name]
    rng = np.random.default_rng(0)
    for B, cfg in CFGS:
        if not gc.config_ok(P, K, B, *cfg):
            continue
        x = (rng.standard_normal((B, K)) * rng.choice([0.05, 1, 8])).astype(np.float16)
        W = (rng.standard_normal((N, K)) * 0.05).astype(np.float16)
        b = rng.standard_normal(N).astype(np.float16)
        for bias in (None, b):
            for f32 in (True, False):
                y = gc.gemv_host(x, W, bias, P, cfg, out_f32=f32)
                r = evaluate_params(P, x, W, bias, f32=f32)
                assert (_bits(y) == _bits(r)).all(), (name, B, cfg, bias is None, f32)


@needs_gxx
def test_host_kernel_negative_control():
    rng = np.random.default_rng(1)
    for name, alt in [("q_proj", {"S": 1, "acc": "one"}), ("k_proj", {"lred": "seq"}), ("lm_head", {"L": 16})]:
        N, K = SHAPES[name]
        P = PARAMS[name]
        x = rng.standard_normal((4, K)).astype(np.float16)
        W = (rng.standard_normal((N, K)) * 0.05).astype(np.float16)
        y = gc.gemv_host(x, W, None, dict(P, **alt), (4, 64, 2), out_f32=True)
        assert (y != evaluate_params(P, x, W, None, f32=True)).mean() > 0.3, name


def test_nvrtc_compiles_for_t4():
    try:
        from torch.cuda import _utils as cu
        cu._get_gpu_rtc_library()
    except Exception as e:                       # pragma: no cover - PyTorch without NVRTC
        pytest.skip(f"NVRTC not loadable: {e}")
    for name in ("q_proj", "k_proj", "lm_head"):
        P = PARAMS[name]
        for B, cfg in [(2, (8, 64, 4)), (8, (4, 128, 4))]:
            cubin, log = gc.compile_cubin(gc.defines(P, B, *cfg) + gc.SOURCE, "75", verbose=True)
            assert len(cubin) > 1000
            assert "0 bytes spill stores" in log, log
