"""Offline: rebuild cuBLAS's summation tree from tools/probe_gemv_order.py's answers and check it bit for bit.

For a shape whose every pair (i, j) was asked (K <= 2048), the subtree sizes fix the tree completely: the root's
children are the groups of products that meet below the root, and so on down (additions commute, so left/right
does not matter). The rebuilt tree is then evaluated in float32, one rounding per addition, on the random test
rows the probe saved, and compared with cuBLAS's fp16 outputs (with and without the bias).

    python tools/gemv_order_fit.py results/gemv_order_probe.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.setrecursionlimit(100000)


def build_tree(lca, leaves=None):
    """lca[i, j] = size of the smallest subtree holding i and j (full matrix). Returns a nested structure:
    an int (a product) or a list of children. Raises ValueError if the answers are not a tree."""
    K = lca.shape[0]
    leaves = list(range(K)) if leaves is None else leaves

    def split(S):
        if len(S) == 1:
            return S[0]
        Sa = np.array(S)
        rest = Sa
        kids = []
        while rest.size:
            a = rest[0]
            sub = rest[lca[a, rest] < len(S)]
            if sub.size == 0 or a not in sub:
                sub = np.array([a])
            kids.append(sub)
            rest = rest[~np.isin(rest, sub)]
        if len(kids) == 1:
            raise ValueError(f"subtree of size {len(S)} does not split (first leaf {S[0]})")
        for kd in kids:                          # every pair inside a child must meet within the child
            a = kd[0]
            if lca[a, kd].max() > kd.size:
                raise ValueError(f"inconsistent sizes in a child of size {kd.size} (leaf {a})")
        return [split(sorted(kd.tolist())) for kd in kids]

    return split(leaves)


def evaluate(tree, prod):
    """prod: float32 [rows, K]. Each addition rounds to float32 (numpy float32 arithmetic)."""
    if isinstance(tree, (int, np.integer)):
        return prod[:, tree]
    vals = [evaluate(t, prod) for t in tree]
    acc = vals[0]
    for v in vals[1:]:
        acc = (acc + v).astype(np.float32)
    return acc


def describe(tree, depth=0, limit=3):
    """A short text picture of the top of the tree: child sizes per level."""
    def size(t):
        return 1 if isinstance(t, (int, np.integer)) else sum(size(c) for c in t)
    if isinstance(tree, (int, np.integer)) or depth >= limit:
        return str(size(tree))
    return "[" + ", ".join(describe(c, depth + 1, limit) for c in tree) + "]"


def leaves_in_order(tree):
    if isinstance(tree, (int, np.integer)):
        return [int(tree)]
    return [x for c in tree for x in leaves_in_order(c)]


def check(d, name):
    anchors = d[f"{name}_anchors"]
    lca = d[f"{name}_lca"]
    K = lca.shape[1]
    out = {"K": int(K)}
    if len(anchors) != K:
        out["note"] = f"only {len(anchors)} anchors: no full rebuild"
        return out, None
    tree = build_tree(lca)
    out["top"] = describe(tree)
    x, W, b, y, yb = (d[f"{name}_{k}"] for k in ("x", "W", "b", "y", "yb"))
    bad, badb = 0, 0
    for t in range(x.shape[0]):
        prod = (x[t].astype(np.float32)[None, :] * W.astype(np.float32))      # exact: fp16 x fp16 fits fp32
        acc = evaluate(tree, prod)
        bad += int((acc.astype(np.float16) != y[t]).sum())
        if np.any(b):
            badb += int(((acc + b.astype(np.float32)).astype(np.float32).astype(np.float16) != yb[t]).sum())
    out["mismatch_no_bias"] = bad
    out["mismatch_bias"] = badb if np.any(b) else None
    out["rows_checked"] = int(W.shape[0] * x.shape[0])
    return out, tree


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/gemv_order_probe.npz")
    d = np.load(path)
    names = sorted({k.rsplit("_", 1)[0] for k in d.files if k.endswith("_lca")})
    report = {}
    for nm in names:
        try:
            r, _ = check(d, nm)
        except ValueError as e:
            r = {"error": str(e)}
        report[nm] = r
        print(nm, json.dumps(r))
    return report


if __name__ == "__main__":
    main()
