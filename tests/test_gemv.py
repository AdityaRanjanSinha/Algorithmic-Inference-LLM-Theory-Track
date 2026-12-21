"""Round 13: the summation-order families (tools/gemv_family.py) and the multi-row kernel (dotc/gemv.py).

The kernel needs a GPU, so on CPU it runs under Triton's interpreter (TRITON_INTERPRET=1, set before Triton is
imported; hence a subprocess). Orders are compared on the float32 sums before the final fp16 rounding: random
fp16 outputs almost never show a different order (the negative control checks the comparison is sensitive).
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCRIPT = r'''
import sys
import numpy as np, torch
sys.path.insert(0, %r)
from dotc import gemv as G
from tools.gemv_family import evaluate_params
rng = np.random.default_rng(0)
cases = [
    (dict(L=16, V=4, layout="interleave", acc="one", lred="half"), 256),
    (dict(L=8, V=4, layout="interleave", acc="v", vcomb="seq", lred="adj"), 128),
    (dict(L=4, V=2, layout="block", acc="uv", U=2, vcomb="half", ucomb="seq", lred="half"), 64),
    (dict(L=64, V=2, layout="interleave", acc="one", lred="half", warp=32, wcomb="seq"), 256),
    (dict(L=128, V=1, layout="interleave", acc="one", lred="adj", warp=32, wcomb="half"), 512),
    (dict(L=16, V=8, layout="interleave", acc="uv", U=4, vcomb="adj", ucomb="half", lred="adj"), 1024),
]
for P, K in cases:
    N = 12
    for B in (1, 3, 8):
        W = (rng.standard_normal((N, K)) * 0.05).astype(np.float16)
        bias = (rng.standard_normal(N) * 0.5).astype(np.float16)
        x = (rng.standard_normal((B, K)) * rng.choice([0.05, 1, 8])).astype(np.float16)
        tx, tW, tb = torch.from_numpy(x), torch.from_numpy(W), torch.from_numpy(bias)
        assert (G.gemv(tx, tW, None, P, out_f32=True).numpy() == evaluate_params(P, x, W, f32=True)).all(), (P, B)
        assert (G.gemv(tx, tW, tb, P).numpy() == evaluate_params(P, x, W, bias)).all(), (P, B, "bias")
# negative control: the kernel run with one order, compared with another, must differ in the float32 sums
K, N, B = 1024, 16, 4
W = (rng.standard_normal((N, K)) * 0.05).astype(np.float16)
x = rng.standard_normal((B, K)).astype(np.float16)
base = dict(L=16, V=4, layout="interleave", acc="uv", U=2, vcomb="seq", ucomb="half", lred="half")
got = G.gemv(torch.from_numpy(x), torch.from_numpy(W), None, base, out_f32=True).numpy()
for change in ({"lred": "adj"}, {"layout": "block"}, {"vcomb": "half"}, {"acc": "one"}, {"U": 4}):
    assert (got != evaluate_params({**base, **change}, x, W, f32=True)).any(), change
# the shipped parameter sets against cuBLAS's own outputs saved on the T4 (tools/probe_gemv_order.py)
import json, os
npz = os.path.join(%r, "results", "gemv_order_probe.npz")
if os.path.exists(npz) and G.PARAMS_FILE.exists():
    d = np.load(npz)
    for nm, v in json.loads(G.PARAMS_FILE.read_text()).items():
        P = v["params"]
        rows = 8
        x, W, b, y, yb = (d[f"{nm}_{k}"] for k in ("x", "W", "b", "y", "yb"))
        W = np.ascontiguousarray(W[:rows])
        tx, tW = torch.from_numpy(x), torch.from_numpy(W)
        assert (G.gemv(tx, tW, None, P).numpy() == y[:, :rows]).all(), nm
        assert (G.gemv(tx, tW, None, P, out_f32=True).numpy() == evaluate_params(P, x, W, f32=True)).all(), nm
        if np.any(b):
            assert (G.gemv(tx, tW, torch.from_numpy(b[:rows]), P).numpy() == yb[:, :rows]).all(), nm + " bias"
    print("T4-PARAMS-OK")
print("GEMV-OK")
''' % (str(ROOT), str(ROOT))


def test_kernel_follows_each_order_and_tells_them_apart():
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", PYTHONWARNINGS="ignore")
    out = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=900)
    assert "GEMV-OK" in out.stdout, out.stdout[-2000:] + out.stderr[-3000:]
    if (ROOT / "results" / "gemv_order_probe.npz").exists() and (ROOT / "dotc" / "gemv_params.json").exists():
        assert "T4-PARAMS-OK" in out.stdout


def _fake_probe(name, K, P0, anchors=None, bias=True, rows=16, seed=0):
    """What tools/probe_gemv_order.py would save if cuBLAS used order P0."""
    from tools.gemv_family import evaluate_params, family_tree, lca_rows
    rng = np.random.default_rng(seed)
    anc = np.arange(K) if anchors is None else np.asarray(anchors)
    lca = lca_rows(family_tree(K, P0), K, anc)
    lca[np.arange(len(anc)), anc] = 1
    W = (rng.standard_normal((rows, K)) * 0.05).astype(np.float16)
    b = (rng.standard_normal(rows) * 0.5).astype(np.float16) if bias else np.zeros(rows, np.float16)
    x = np.stack([(rng.standard_normal(K) * sc).astype(np.float16) for sc in (0.05, 1.0, 8.0)])
    return {f"{name}_anchors": anc.astype(np.int32), f"{name}_lca": lca.astype(np.int32), f"{name}_x": x,
            f"{name}_W": W, f"{name}_b": b, f"{name}_y": evaluate_params(P0, x, W),
            f"{name}_yb": evaluate_params(P0, x, W, b) if bias else np.zeros((3, rows), np.float16)}


def test_fit_recovers_a_hidden_order():
    from tools.gemv_family import canonical, family_tree, fit_shape
    P0 = dict(L=16, V=4, layout="interleave", acc="uv", U=2, vcomb="seq", ucomb="half", lred="half")
    d = _fake_probe("q", 256, P0)
    ok = fit_shape(d, "q")
    assert ok and all(canonical(family_tree(256, P)) == canonical(family_tree(256, P0)) for P in ok)
    # anchors only (as for down_proj, K = 8960, on the T4)
    P1 = dict(L=32, V=4, layout="interleave", acc="one", lred="half")
    K = 1024
    d = _fake_probe("down", K, P1, anchors=sorted(set(range(64)) | set(range(0, K, 64))), bias=False)
    ok = fit_shape(d, "down")
    assert ok and all(canonical(family_tree(K, P)) == canonical(family_tree(K, P1)) for P in ok)
