"""Round 11 probe: in which ORDER does cuBLAS add up the products of a one-token (decode) matrix-vector product?

Why. A decode multiplies one hidden-state row by each weight matrix. cuBLAS runs this as a matrix-vector kernel
whose additions happen in some fixed order (threads each sum a part of the row, then the parts are combined).
Stacking several streams' rows into one product switches to a different kernel, with a different order, and
flips tokens. If we knew the exact order, we could write our own kernel that reads each weight once and computes
SEVERAL streams' rows, each in exactly cuBLAS's order: the oracle's bits, at the cost of about one decode for a
whole round of streams.

How (the idea of FPRev, "Revealing the order of floating-point summation", USENIX ATC 2025). The additions form
a tree over the K products. Give one output row the products +B at position i, -B at position j, and a tiny
value u at the other positions, with B so large that B + (any sum of u's) rounds back to B. Every u that is
added into i's or j's partial sum before i and j meet is swallowed; every other u survives. So the output is
u x (number of positions outside the subtree where i and j meet): each output row tells us the size of one
subtree. Every row of one call is a separate question, so one call answers thousands of them.

We ask, for each matrix shape of a decode and several anchor positions i, about every j. Counts above 2047 are
not exact in fp16, so positions are split into windows of at most 2047 and the window counts are summed.

The probe also saves raw test data (random x, the first 64 weight rows, cuBLAS's outputs; with and without the
bias) so a hypothesis about the order can be checked bit for bit offline, without a GPU.

    python tools/probe_gemv_order.py --out results/gemv_order_probe.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

B_BIG = 2.0 ** 15            # fp16-representable; fp32 ulp(2^15) = 2^-8
U_SMALL = 2.0 ** -23         # fp16 subnormal; 8960 * 2^-23 < 2^-9 = half an ulp of B, so all u's are swallowed
WIN = 2047                   # counts up to 2047 are exact in fp16


def anchors_for(K):
    if K <= 2048:                 # every pair: the whole tree can be rebuilt
        return list(range(K))
    a = set(range(256)) | set(range(0, K, 64)) | {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 24, 31, 32, 33, 63, 64, 65, 127, 128, 129,
         255, 256, 511, 512, 767, 768, 1023, 1024, K // 2, K - 2, K - 1}
    return sorted(x for x in a if 0 <= x < K)


@torch.inference_mode()
def lca_sizes(N, K, dev, anchors, bias=False):
    """For each anchor i and every j: size of the smallest subtree of the summation tree that holds both
    products i and j (1 when j == i)."""
    nwin = (K + WIN - 1) // WIN
    A = torch.tensor(anchors, device=dev)
    ii = A.repeat_interleave(K * nwin)
    jj = torch.arange(K, device=dev).repeat_interleave(nwin).repeat(len(anchors))
    ww = torch.arange(nwin, device=dev).repeat(K * len(anchors))
    x = torch.ones(1, 1, K, dtype=torch.float16, device=dev)
    col = torch.arange(K, device=dev).view(1, K)
    u = torch.tensor(U_SMALL, dtype=torch.float16, device=dev)
    zero = torch.tensor(0.0, dtype=torch.float16, device=dev)
    counts = torch.empty(ii.numel(), dtype=torch.float64, device=dev)
    # q/k/v have a bias: the decode runs F.linear with it (a different call path than without), so ask with a
    # zero bias; adding 0 changes no sum
    zb = torch.zeros(N, dtype=torch.float16, device=dev) if bias else None
    for s in range(0, ii.numel(), N):
        e = min(s + N, ii.numel())
        n = e - s
        W = torch.zeros(N, K, dtype=torch.float16, device=dev)
        i, j = ii[s:e], jj[s:e]
        W[:n] = torch.where((col // WIN) == ww[s:e].view(n, 1), u, zero)
        r = torch.arange(n, device=dev)
        W[r, i] = 0.0
        W[r, j] = 0.0
        d = i != j
        W[r[d], i[d]] = B_BIG
        W[r[d], j[d]] = -B_BIG
        counts[s:e] = F.linear(x, W, zb).view(-1)[:n].double() / U_SMALL
    c = counts.view(len(anchors), K, nwin).sum(-1)
    frac = (c - c.round()).abs().max().item()
    # survivors are the u's outside the subtree; the subtree holds i, j and the swallowed u's
    return (K - c).round().to(torch.int32).cpu().numpy(), frac


@torch.inference_mode()
def test_data(N, K, dev, bias, rows=64, seed=0):
    """cuBLAS outputs for random inputs, to check an order hypothesis offline."""
    g = torch.Generator(device=dev).manual_seed(seed)
    W = (torch.randn(N, K, generator=g, device=dev) * 0.05).half()
    b = (torch.randn(N, generator=g, device=dev) * 0.5).half() if bias else None
    xs, ys, ybs = [], [], []
    for sc in (0.05, 1.0, 8.0):
        x = (torch.randn(1, 1, K, generator=g, device=dev) * sc).half()
        xs.append(x.view(-1).cpu().numpy())
        ys.append(F.linear(x, W).view(-1)[:rows].cpu().numpy())
        ybs.append(F.linear(x, W, b).view(-1)[:rows].cpu().numpy() if bias else np.zeros(rows, np.float16))
    return dict(x=np.stack(xs), W=W[:rows].cpu().numpy(), b=(b[:rows].cpu().numpy() if bias else np.zeros(rows, np.float16)),
                y=np.stack(ys), yb=np.stack(ybs))


def kernels(N, K, dev, bias):
    from torch.profiler import ProfilerActivity, profile
    W = torch.randn(N, K, device=dev).half()
    b = torch.randn(N, device=dev).half() if bias else None
    x = torch.randn(1, 1, K, device=dev).half()
    F.linear(x, W, b)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        F.linear(x, W, b)
        torch.cuda.synchronize()
    return [e.name[:140] for e in prof.events() if str(getattr(e, "device_type", "")).endswith("CUDA")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/gemv_order_probe.npz")
    ap.add_argument("--cpu-smoke", action="store_true")
    args = ap.parse_args()
    dev = "cpu" if args.cpu_smoke else "cuda"
    if not args.cpu_smoke:
        assert torch.cuda.is_available(), "run on a Colab T4"
    shapes = [("q_proj", 1536, 1536, True), ("k_proj", 256, 1536, True), ("o_proj", 1536, 1536, False),
              ("gate_proj", 8960, 1536, False), ("down_proj", 1536, 8960, False), ("lm_head", 151936, 1536, False)]
    if args.cpu_smoke:
        shapes = [("q_proj", 64, 96, True), ("down_proj", 32, 2100, False)]
    arrays, meta = {}, {"gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu (smoke)",
                        "torch": torch.__version__, "B": B_BIG, "u": U_SMALL, "win": WIN, "shapes": {}}
    for name, N, K, bias in shapes:
        t = time.time()
        anc = anchors_for(K)
        size, frac = lca_sizes(N, K, dev, anc, bias)
        arrays[f"{name}_anchors"] = np.array(anc, np.int32)
        arrays[f"{name}_lca"] = size
        td = test_data(N, K, dev, bias)
        for k, v in td.items():
            arrays[f"{name}_{k}"] = v
        kn = kernels(N, K, dev, bias) if dev == "cuda" else []
        sizes0 = size[0]
        meta["shapes"][name] = dict(N=N, K=K, bias=bias, kernels=kn, max_fraction_error=frac,
                                    lca0_first64=sizes0[:64].tolist(), seconds=round(time.time() - t, 1))
        print(f"{name:10s} N={N:6d} K={K:5d} kernels {kn}", flush=True)
        print(f"   subtree size of (0, j), j = 0..63: {sizes0[:64].tolist()}")
        print(f"   distinct sizes for anchor 0: {sorted(set(sizes0.tolist()))[:40]}  (count non-integer: {frac:.2e})")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    Path(args.out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print("wrote", args.out, "and", Path(args.out).with_suffix(".json"))


if __name__ == "__main__":
    main()
