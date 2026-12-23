"""Round 21: wavefront prefill (chunks of one prompt in flight together). On CPU the chunks run one after another
(a valid order of the same dependencies), which checks the arithmetic against transformers bit for bit."""
import pytest
import torch

from dotc.wavefront import WavefrontPrefill, check_wavefront
from tests.helpers import tiny_qwen


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("P", [1, 2, 3])
def test_wavefront_exact(dtype, P):
    model = tiny_qwen(dtype, seed=7, vocab=900, hidden=256, layers=3, heads=8, kv=2, inter=512)
    wf = WavefrontPrefill(model, P, "cpu", capture=False)
    ok, why = check_wavefront(model, "cpu", wf)
    assert ok, why


def test_wavefront_check_catches_a_difference():
    """Negative control: chunk 1 attending with chunk 0's mask (no causal mask inside the chunk) must fail."""
    model = tiny_qwen(torch.float32, seed=7, vocab=900, hidden=256, layers=2, heads=8, kv=2, inter=512)
    wf = WavefrontPrefill(model, 2, "cpu", capture=False)
    wf.masks[1] = torch.ones_like(wf.masks[1]) if wf.masks[1] is not None else None
    ok, why = check_wavefront(model, "cpu", wf)
    assert not ok, why
