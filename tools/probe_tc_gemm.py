"""T4 probe (round 16): can our own tensor-core kernel reproduce cuBLAS's prompt-chunk products bit for bit?

For each projection shape of Qwen2.5-1.5B (q, k with bias; o, gate, down, output head) it
  A. lists the cuBLAS kernels F.linear runs for row counts 1 .. 768 (they change with the row count);
  B. runs every order variant of dotc/tc_gemm.py (operand role, number of accumulators, how K is split among them,
     how they are added, bias in float32 or after rounding) against F.linear on [1, M, K] inputs: random inputs at
     three scales, real hidden states of a prompt, and order-revealing inputs (two huge products of opposite sign
     among ones: which ones survive depends on where the pair meets in the adding order). A variant that matches
     every output for every input and row count is a candidate for a fast exact prefill kernel;
  C. saves cuBLAS's answers to the order-revealing inputs (results/tc_gemm_probe.npz) for offline fitting.

    python tools/probe_tc_gemm.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROWS_A = (1, 2, 8, 16, 31, 32, 59, 64, 96, 127, 128, 256, 384, 768)
ROWS_B = (128, 59, 16, 100, 127, 256, 768)


def kernels_of(fn):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = []
    for e in prof.events():
        low = e.name.lower()
        if e.device_type.name == "CUDA" and any(w in low for w in ("gemm", "gemv", "cutlass", "splitk", "reduce")):
            if e.name not in names:
                names.append(e.name[:110])
    return names


def adversarial(M, N, K, seed, device):
    """x [M, K], W [N, K] (fp16): row m of x and row n = m of W hold a pair of huge products +2^25 and -2^25 at
    positions (i_m, j_m); every other product of output (m, m) is 1. Pairs: neighbours, fixed distances, random."""
    rng = np.random.default_rng(seed)
    pairs = []
    dists = [1, 2, 4, 7, 8, 9, 15, 16, 24, 31, 32, 33, 48, 63, 64, 96, 127, 128, 192, 255, 256, 384, 511, 512, 768,
             1023, 1024, 1535, 2048, 4096, 8191]
    for m in range(M):
        if m < len(dists) * 2 and dists[m // 2] < K:
            d = dists[m // 2]
            i = int(rng.integers(0, K - d)) if m % 2 else 0
            pairs.append((i, i + d))
        else:
            i, j = sorted(rng.choice(K, 2, replace=False).tolist())
            pairs.append((i, j))
    x = torch.ones(M, K, dtype=torch.float16)
    W = torch.ones(N, K, dtype=torch.float16)
    for m, (i, j) in enumerate(pairs):
        x[m, i] = 4096.0
        x[m, j] = 4096.0
        if m < N:
            W[m, i] = 8192.0
            W[m, j] = -8192.0
    return x.to(device), W.to(device), np.array(pairs)


@torch.inference_mode()
def main():
    from bench.run_practice import load_target
    from dotc import tc_gemm as T
    t0 = time.time()
    model, _ = load_target("cuda")
    L = model.model.layers[14]
    mods = {"q_proj": L.self_attn.q_proj, "k_proj": L.self_attn.k_proj, "o_proj": L.self_attn.o_proj,
            "gate_proj": L.mlp.gate_proj, "down_proj": L.mlp.down_proj, "lm_head": model.lm_head}
    # real inputs of these projections while the oracle reads a 768-token prompt in 128-token chunks
    acts, hooks = {}, []
    for nm, mod in mods.items():
        hooks.append(mod.register_forward_hook(lambda m, i, o, nm=nm: acts.setdefault(nm, []).append(
            i[0].reshape(-1, i[0].shape[-1]).clone())))
    ids = torch.randint(1, model.config.vocab_size, (768,), generator=torch.Generator().manual_seed(5)).tolist()
    cache = None
    for s in range(0, 768, 128):
        out = model(input_ids=torch.tensor([ids[s:s + 128]], device="cuda"), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
    for h in hooks:
        h.remove()
    del cache, out
    real = {nm: torch.cat(v, 0).half() for nm, v in acts.items()}        # [768, K]
    res = {"kernels": {}, "shapes": {}}
    npz = {}
    log = []

    def say(s):
        print(s, flush=True)
        log.append(s)

    for nm, mod in mods.items():
        N, K = mod.weight.shape
        W, b = mod.weight, mod.bias
        res["kernels"][nm] = {}
        for M in ROWS_A:
            x = torch.randn(1, M, K, device="cuda").half()
            res["kernels"][nm][M] = kernels_of(lambda: F.linear(x, W, b))
        say(f"{nm:10s} N={N:6d} K={K:5d} cuBLAS kernels by rows: " +
            "; ".join(f"{M}: {','.join(k.split('(')[0][-60:] for k in v)}" for M, v in res["kernels"][nm].items()))
        vs = [v for v in T.variants() if T.usable(v, K)]
        epis = (0, 1) if b is not None else (0,)

        def run_all(x2, Wt, bt, M, cands):
            ref = F.linear(x2.view(1, M, K), Wt, bt).view(M, -1)
            out = {}
            for v, epi in cands:
                y = T.gemm(x2, Wt, bt, v, epi=epi)
                bad = int((y != ref).sum())
                d = (y.float() - ref.float()).abs().max().item()
                out[(T.name(v), epi)] = (bad, d)
            return out

        # filter on M = 128 random inputs, then everything on the survivors
        x = torch.randn(128, K, device="cuda").half()
        first = run_all(x, W, b, 128, [(v, e) for v in vs for e in epis])
        ranked = sorted(first.items(), key=lambda kv: kv[1][0])
        survivors = [(v, e) for v in vs for e in epis if first[(T.name(v), e)][0] == 0]
        say(f"   M=128 random: {len(survivors)} of {len(first)} variants exact; closest: " +
            ", ".join(f"{k[0]}/epi{k[1]}: {v[0]} bad, max diff {v[1]:.3g}" for k, v in ranked[:4]))
        table = {}
        for M in ROWS_B:
            ins = [("rand0.05", torch.randn(M, K, device="cuda").half() * 0.05),
                   ("rand1", torch.randn(M, K, device="cuda").half()),
                   ("rand8", (torch.randn(M, K, device="cuda") * 8).half())]
            if M <= real[nm].shape[0]:
                ins.append(("real", real[nm][-M:].contiguous()))
            for tag, xin in ins:
                r = run_all(xin, W, b, M, survivors)
                for k, v in r.items():
                    table.setdefault(f"{k[0]}/epi{k[1]}", {})[f"{M}:{tag}"] = v[0]
            # order-revealing inputs (synthetic weights of the same shape, no bias)
            xa, Wa, pairs = adversarial(M, N, K, seed=M, device="cuda")
            ref = F.linear(xa.view(1, M, K), Wa).view(M, N)
            npz[f"{nm}_M{M}_pairs"] = pairs
            npz[f"{nm}_M{M}_diag"] = ref.diagonal()[: min(M, N)].float().cpu().numpy()
            for v, e in survivors:
                y = T.gemm(xa, Wa, None, v, epi=e)
                table.setdefault(f"{T.name(v)}/epi{e}", {})[f"{M}:adv"] = int((y != ref).sum())
            if M == 128:     # also every variant on the order-revealing input: which come closest?
                adv = run_all(xa, Wa, None, M, [(v, 0) for v in vs])
                best = sorted(adv.items(), key=lambda kv: kv[1][0])[:5]
                say(f"   M=128 order-revealing, all variants: closest " +
                    ", ".join(f"{k[0]}: {v[0]} bad" for k, v in best))
            del Wa
        exact = [k for k, row in table.items() if all(c == 0 for c in row.values())]
        res["shapes"][nm] = dict(N=N, K=K, first_pass={f"{k[0]}/epi{k[1]}": v for k, v in ranked[:12]},
                                 survivors=table, exact_everywhere=exact)
        say(f"   exact on every input and row count {ROWS_B}: {exact if exact else 'none'}")
        if not exact and table:
            worst = {k: {c: n for c, n in row.items() if n} for k, row in table.items()}
            say(f"   where the M=128 survivors fail: {json.dumps(dict(list(worst.items())[:4]))[:600]}")
        torch.cuda.empty_cache()
    res["seconds"] = round(time.time() - t0, 1)
    res["torch"] = torch.__version__
    Path("results").mkdir(exist_ok=True)
    Path("results/tc_gemm_probe.json").write_text(json.dumps(res, indent=1, default=str))
    np.savez_compressed("results/tc_gemm_probe.npz", **npz)
    say(f"wrote results/tc_gemm_probe.json and .npz in {res['seconds']} s")
    exact_all = [nm for nm, r in res["shapes"].items() if r["exact_everywhere"]]
    say(f"VERDICT: own tensor-core kernel matches cuBLAS bit for bit on {exact_all if exact_all else 'no shape'}")


if __name__ == "__main__":
    main()
