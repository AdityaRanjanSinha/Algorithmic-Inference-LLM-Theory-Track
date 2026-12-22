"""Merged elementwise kernels (dotc/fused.py) against eager PyTorch and transformers, bit for bit.

Triton kernels need a GPU, so on CPU they run under Triton's interpreter (TRITON_INTERPRET=1), which must be set
before Triton is imported; hence a subprocess. SiLU is the exception: CPU PyTorch's exp is not CUDA's expf, so on
CPU the merged path uses eager SiLU, and the exhaustive SiLU check runs at graph build on the GPU instead.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = r'''
import sys, torch
sys.path.insert(0, %r)
from tests.helpers import tiny_qwen
from dotc import fused
from dotc.graphs import SegmentedForward, self_check, check_partial
model = tiny_qwen(torch.float16, hidden=128, inter=256, vocab=512, layers=2, heads=4, kv=2)
ok, why = fused.check_fused(model, "cpu", n_values=(1, 5, 128))
assert ok, why
s1, s128 = (SegmentedForward(model, n, "cpu", False, fused=True) for n in (1, 128))
assert s1.fused and s128.fused
res = self_check(model, "cpu", s1, s128)
assert res == {"decode": True, "chunk": True}, res
assert check_partial(model, "cpu", SegmentedForward(model, 37, "cpu", False, fused=True))[0]
s128.capture_first()                       # round 20: first chunk with attention inside the pass, merged kernels
assert s128.first == "eager"
assert self_check(model, "cpu", s1, s128, seed=1) == {"decode": True, "chunk": True}
print("FUSED-OK")
''' % str(ROOT)


def test_merged_kernels_bitwise_equal_to_eager_and_transformers():
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", PYTHONWARNINGS="ignore")
    out = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=600)
    assert "FUSED-OK" in out.stdout, out.stdout[-2000:] + out.stderr[-3000:]
