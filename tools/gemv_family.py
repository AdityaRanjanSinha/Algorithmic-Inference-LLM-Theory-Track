"""Families of summation orders that a GPU matrix-vector kernel can use, and a search for the one cuBLAS uses.

A matrix-vector kernel splits each dot product of length K over threads ("lanes"). Each lane loads V neighbouring
values at a time and keeps running sums (one, or one per vector slot and per unrolled iteration); at the end the
running sums are added up and the lanes are combined by a shuffle tree. Every choice fixes the order of the
float32 additions, i.e. a binary tree over the K products. This file:

  * builds that tree from a parameter set (`family_tree`), in the nested-list format of tools/gemv_order_fit.py;
  * compares trees up to the order of the two operands of each addition (`canonical`);
  * searches the parameter sets for one whose tree equals a tree recovered on the T4 (`search`), and checks a
    parameter set against cuBLAS's saved outputs for shapes too long for a full recovery (down_proj, K = 8960).

    python tools/gemv_family.py results/gemv_order_probe.npz      # fit every shape, write dotc/gemv_params.json

The matching kernel (dotc/gemv.py) runs the same parameter set for several input rows at once.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.setrecursionlimit(100000)

LAYOUTS = ("interleave", "block")      # lane l reads slots l*V.. of every L*V stretch / one contiguous stretch
COMBINES = ("seq", "half", "adj")       # left fold / pairs at distance n/2 first / neighbours first


def _fold(items):
    t = items[0]
    for x in items[1:]:
        t = [t, x]
    return t


def _combine(items, how):
    if len(items) == 1:
        return items[0]
    if how == "seq":
        return _fold(items)
    items = list(items)
    if len(items) & (len(items) - 1):
        raise ValueError("tree combine needs a power of two")
    while len(items) > 1:
        n = len(items) // 2
        if how == "half":
            items = [[items[i], items[i + n]] for i in range(n)]
        else:
            items = [[items[2 * i], items[2 * i + 1]] for i in range(n)]
    return items[0]


def lane_positions(K, P):
    """For each lane l: its products' positions, in the order its loop visits them, grouped by iteration j:
    positions[l][j] = list of V positions."""
    L, V, layout = P["L"], P["V"], P["layout"]
    if K % (L * V):
        raise ValueError(f"K={K} is not a multiple of L*V={L * V}")
    J = K // (L * V)
    if layout == "interleave":
        return [[[j * L * V + l * V + v for v in range(V)] for j in range(J)] for l in range(L)]
    return [[[l * J * V + j * V + v for v in range(V)] for j in range(J)] for l in range(L)]


def lane_tree(pos, P):
    """One lane's running sums and how they are added up at the end.
    acc = "one":  a single running sum over (j, v) in loop order;
    acc = "v":    one running sum per vector slot v (over j), then combined with vcomb;
    acc = "uv":   one per (j mod U, v), combined over v (vcomb) inside each u, then over u (ucomb);
    acc = "seg":  the J iterations cut into S contiguous segments (a K-tile loop), one running sum per segment
                  over (j, v) in loop order, then the segment sums added in order."""
    mode = P["acc"]
    if mode == "one":
        return _fold([p for grp in pos for p in grp])
    if mode == "seg":
        S = P["S"]
        js = len(pos) // S
        return _fold([_fold([p for grp in pos[s * js:(s + 1) * js] for p in grp]) for s in range(S)])
    V = len(pos[0])
    if mode == "v":
        return _combine([_fold([grp[v] for grp in pos]) for v in range(V)], P["vcomb"])
    U = P["U"]
    per_u = []
    for u in range(U):
        js = pos[u::U]
        per_u.append(_combine([_fold([grp[v] for grp in js]) for v in range(V)], P["vcomb"]))
    return _combine(per_u, P["ucomb"])


def family_tree(K, P):
    lanes = [lane_tree(p, P) for p in lane_positions(K, P)]
    W = P.get("warp", 32)
    if P["L"] <= W:
        return _combine(lanes, P["lred"])
    warps = [_combine(lanes[w:w + W], P["lred"]) for w in range(0, P["L"], W)]
    return _combine(warps, P["wcomb"])


def canonical(t):
    """Tree up to swapping the two operands of any addition: children sorted by their smallest leaf."""
    if isinstance(t, (int, np.integer)):
        return int(t)
    kids = sorted((canonical(c) for c in t), key=_minleaf)
    return tuple(kids)


def _minleaf(t):
    return t if isinstance(t, int) else _minleaf(t[0])


def param_sets(K):
    """Every parameter set of the family that fits K (a few thousand)."""
    out = []
    for L, V, layout in itertools.product((1, 2, 4, 8, 16, 32, 64, 128, 256), (1, 2, 4, 8), LAYOUTS):
        if K % (L * V):
            continue
        J = K // (L * V)
        base = dict(L=L, V=V, layout=layout)
        accs = [dict(acc="one")] + [dict(acc="seg", S=S) for S in range(2, 17) if J % S == 0]
        if V > 1:
            accs += [dict(acc="v", vcomb=c) for c in COMBINES if c == "seq" or V & (V - 1) == 0]
        for U in (2, 4, 8):
            if J % U == 0:
                for vc in COMBINES:
                    if vc != "seq" and V & (V - 1):
                        continue
                    for uc in COMBINES:
                        accs.append(dict(acc="uv", U=U, vcomb=vc, ucomb=uc))
        reds = []
        for lr in ("half", "adj", "seq"):
            if lr == "seq" and L > 32:
                continue
            if L > 32:
                for wc in COMBINES:
                    reds.append(dict(lred=lr, warp=32, wcomb=wc))
            else:
                reds.append(dict(lred=lr))
        for a, r in itertools.product(accs, reds):
            out.append({**base, **a, **r})
    return out


def search(tree, K):
    """All parameter sets whose tree equals `tree` up to operand order."""
    target = canonical(tree)
    hits = []
    for P in param_sets(K):
        try:
            if canonical(family_tree(K, P)) == target:
                hits.append(P)
        except ValueError:
            pass
    return hits


def evaluate_params(P, x, W, bias=None, f32=False):
    """Emulate the kernel with numpy: x [T, K] fp16, W [N, K] fp16 -> fp16 [T, N] (float32 sums in the family's
    order, then + bias in float32 if given, then one rounding to fp16; f32=True: before that rounding)."""
    from tools.gemv_order_fit import evaluate
    K = W.shape[1]
    tree = family_tree(K, P)
    out = np.empty((x.shape[0], W.shape[0]), dtype=np.float32 if f32 else np.float16)
    for t in range(x.shape[0]):
        prod = x[t].astype(np.float32)[None, :] * W.astype(np.float32)
        acc = evaluate(tree, prod)
        if bias is not None:
            acc = (acc + bias.astype(np.float32)).astype(np.float32)
        out[t] = acc if f32 else acc.astype(np.float16)
    return out


def check_params(P, d, name):
    """Mismatching outputs of a parameter set against the probe's saved cuBLAS outputs (no bias, and bias)."""
    x, W, b, y, yb = (d[f"{name}_{k}"] for k in ("x", "W", "b", "y", "yb"))
    bad = int((evaluate_params(P, x, W) != y).sum())
    badb = int((evaluate_params(P, x, W, b) != yb).sum()) if np.any(b) else None
    return bad, badb


def lca_rows(tree, K, anchors):
    """[len(anchors), K]: size of the smallest subtree holding anchor a and position j (1 on the diagonal), the
    quantity tools/probe_gemv_order.py measures."""
    order, spans, parent = [], [], []

    def walk(t, par):                         # depth-first numbering: every subtree is an interval [lo, hi)
        node = len(spans)
        spans.append(None)
        parent.append(par)
        if isinstance(t, (int, np.integer)):
            spans[node] = (len(order), len(order) + 1)
            order.append(int(t))
            return
        lo = len(order)
        for c in t:
            walk(c, node)
        spans[node] = (lo, len(order))
    walk(tree, -1)
    pos = np.empty(K, dtype=np.int64)
    pos[np.array(order)] = np.arange(K)
    leaf_node = {order[lo]: n for n, (lo, hi) in enumerate(spans) if hi - lo == 1 and not
                 (parent[n] != -1 and spans[parent[n]] == (lo, hi))}
    out = np.zeros((len(anchors), K), dtype=np.int64)
    for ai, a in enumerate(anchors):
        path, n = [], leaf_node[int(a)]
        while n != -1:
            path.append(n)
            n = parent[n]
        size_by_pos = np.zeros(K, dtype=np.int64)
        for n in reversed(path):                 # root first, deeper intervals overwrite
            lo, hi = spans[n]
            size_by_pos[lo:hi] = hi - lo
        out[ai] = size_by_pos[pos]
    return out


def anchors_agree(P, d, name, limit=None):
    """How many measured anchor answers the family tree gets wrong (0 = consistent); `limit`: first anchors only."""
    anchors = d[f"{name}_anchors"][:limit]
    lca = d[f"{name}_lca"][:limit].astype(np.int64)
    K = lca.shape[1]
    got = lca_rows(family_tree(K, P), K, anchors)
    mask = np.ones_like(lca, dtype=bool)
    mask[np.arange(len(anchors)), np.asarray(anchors)] = False
    return int((got != lca)[mask].sum())


def fit_shape(d, nm, verbose=False):
    """Parameter sets that give the recovered order (full tree, or every anchor answer) AND reproduce the saved
    cuBLAS outputs with and without the bias. Full trees are compared first (cheap); for anchor-only shapes the
    outputs filter first."""
    from tools.gemv_order_fit import build_tree
    anchors, lca = d[f"{nm}_anchors"], d[f"{nm}_lca"]
    K = lca.shape[1]
    sets = param_sets(K)
    if len(anchors) == K:
        target = canonical(build_tree(lca))
        same = []
        for P in sets:
            c = canonical(family_tree(K, P))
            if c == target:
                same.append(P)
        cands = same
        ok = [P for P in cands if check_params(P, d, nm) in ((0, None), (0, 0))]
    else:
        quick = [P for P in sets if anchors_agree(P, d, nm, limit=3) == 0]      # a few anchors first (cheap)
        cands = [P for P in quick if check_params(P, d, nm) in ((0, None), (0, 0))]
        ok = [P for P in cands if anchors_agree(P, d, nm) == 0]
    if verbose:
        print(f"{nm} (K={K}): {len(cands)} candidates, {len(ok)} match order and outputs")
    return ok


def preferred(sets):
    """Among parameter sets with the same tree, the simplest kernel: one running sum (or K-tile segments), most
    lanes, no vector slots."""
    rank = {"one": 0, "seg": 1, "v": 2, "uv": 3}
    return sorted(sets, key=lambda P: (rank[P["acc"]], -P["L"], P["V"], P.get("U", 1)))


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/gemv_order_probe.npz")
    d = np.load(path)
    names = sorted({k.rsplit("_", 1)[0] for k in d.files if k.endswith("_lca")})
    found = {}
    for nm in names:
        K = d[f"{nm}_lca"].shape[1]
        ok = preferred(fit_shape(d, nm))
        print(f"{nm} (K={K}, bias={bool(np.any(d[f'{nm}_b']))}): {len(ok)} parameter sets match the recovered order and "
              f"reproduce cuBLAS's outputs" + (f": {ok[0]}" if ok else ""))
        if ok:
            found[nm] = dict(K=int(K), params=ok[0], alternatives=len(ok))
    out = Path(__file__).resolve().parents[1] / "dotc" / "gemv_params.json"
    if found:
        out.write_text(json.dumps(found, indent=1) + "\n")
        print("wrote", out)
    return found


if __name__ == "__main__":
    main()
