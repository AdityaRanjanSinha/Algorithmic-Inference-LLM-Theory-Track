"""T4 probe (round 17): cuBLAS's split-K slices for every chunk size, how the slices are combined, and the speed of
our own kernel that copies them (dotc/tc_fast.py).

A. Slice scan, every row count 2..128 and every projection shape (with a zero bias where the model has one, so
   cuBLAS picks the same kernel family). Input: all x = 1024, W = 1/1024 (each product 1) except, in output column
   n, the products 8q+7 and 8q+8 (q = n mod (K/8 - 1)) are +-65504*1024 and cancel. In one chain of tensor-core
   steps the result is the same as our own one-chain kernel's (dotc/tc_gemm.py, single accumulator, exact on the
   T4 for gate/head); if a slice boundary falls between steps q and q+1, the two halves are rounded separately
   (fp16: +-inf) and the column differs. So the differing columns list cuBLAS's slice boundaries, in one call.
B. Combine rules: for each shape and a set of row counts, the float32 sums of each slice (our one-chain kernel on
   the slice) are combined by every rule of tc_fast.combine and compared with F.linear on random inputs at three
   scales, real hidden states and order-revealing inputs. A rule that matches everywhere is cuBLAS's arithmetic.
C. Our fast kernel with the 128-row slices and rule: bit-exact vs F.linear at 128 rows, and over 256-768 rows vs
   F.linear chunk by chunk (several chunks in one product); timed against cuBLAS for every tile configuration.
   Writes the plan (slices, rule, best tile per row count) for the engine.

    python tools/probe_splitk.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CHAIN = dict(ROLE=0, S=1, MODE=0, BK=8, LRED=0)
NAME_M = (2, 8, 16, 17, 24, 31, 32, 33, 48, 64, 65, 80, 95, 96, 97, 112, 127, 128)
MB = (128, 127, 112, 100, 97, 96, 95, 80, 65, 64, 59, 48, 33, 32, 31, 24, 17, 16, 9, 8, 2)
MC = (128, 256, 384, 512, 768)
SCAN_BASE = {"q_proj": "q_proj", "k_proj": "k_proj", "v_proj": "k_proj", "o_proj": "o_proj",
             "gate_proj": "gate_proj", "up_proj": "gate_proj", "down_proj": "down_proj", "lm_head": "lm_head"}


def timed(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def scan_weight(N, K, device):
    W = torch.full((N, K), 1.0 / 1024, dtype=torch.float16, device=device)
    n = torch.arange(N, device=device)
    q = n % (K // 8 - 1)
    W[n, 8 * q + 7] = 65504.0
    W[n, 8 * q + 8] = -65504.0
    return W, q.cpu().numpy()


def adversarial(M, N, K, seed, device):
    from tools.probe_tc_gemm import adversarial as adv
    return adv(M, N, K, seed, device)


@torch.inference_mode()
def main():
    from bench.run_practice import load_target
    from dotc import tc_fast as TF
    from dotc import tc_gemm as T
    from tools.probe_tc_gemm import kernels_of
    t0 = time.time()
    log = []

    def say(s):
        print(s, flush=True)
        log.append(s)

    model, _ = load_target("cuda")
    L = model.model.layers[14]
    mods = {"q_proj": L.self_attn.q_proj, "k_proj": L.self_attn.k_proj, "v_proj": L.self_attn.v_proj,
            "o_proj": L.self_attn.o_proj, "gate_proj": L.mlp.gate_proj, "up_proj": L.mlp.up_proj,
            "down_proj": L.mlp.down_proj, "lm_head": model.lm_head}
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
    real = {nm: torch.cat(v, 0).half().contiguous() for nm, v in acts.items()}
    res = {"scan": {}, "kernels": {}, "rules": {}, "fast": {}, "plan": {}}

    # ---------------- A. slice scan ----------------
    for nm in ("q_proj", "k_proj", "o_proj", "gate_proj", "down_proj", "lm_head"):
        mod = mods[nm]
        N, K = mod.weight.shape
        Ws, qcol = scan_weight(N, K, "cuda")
        zb = torch.zeros(N, dtype=torch.float16, device="cuda") if mod.bias is not None else None
        res["scan"][nm] = {}
        res["kernels"][nm] = {}
        Ms = list(range(2, 129)) if nm != "lm_head" else sorted(set(NAME_M + MB))   # the head: a subset (slow)
        for M in Ms:
            x = torch.full((M, K), 1024.0, dtype=torch.float16, device="cuda")
            ref = Fn.linear(x.view(1, M, K), Ws, zb).view(M, N)
            ch = T.gemm(x, Ws, None, CHAIN)
            rows_same = bool((ref == ref[0:1]).all())
            diff = (ref[0] != ch[0]).cpu().numpy()
            nonfin = (~torch.isfinite(ref[0])).cpu().numpy()
            qs = sorted(set(qcol[diff].tolist()))
            full = [q for q in qs if diff[qcol == q].all()]
            res["scan"][nm][M] = dict(bounds=[8 * (q + 1) for q in full], partial=[8 * (q + 1) for q in qs
                                      if q not in full], inf=int(nonfin.sum()), rows_same=rows_same,
                                      ndiff=int(diff.sum()))
            if M in NAME_M:
                res["kernels"][nm][M] = [k.split("(")[0][-70:] for k in kernels_of(lambda: Fn.linear(x.view(1, M, K), Ws, zb))]
        del Ws
        torch.cuda.empty_cache()
        # summary: runs of row counts with the same slices
        runs, prev, start, last = [], None, Ms[0], Ms[0]
        for M in Ms + [None]:
            cur = None if M is None else json.dumps(res["scan"][nm][M]["bounds"])
            if cur != prev:
                if prev is not None:
                    b = json.loads(prev)
                    runs.append(f"M {start}-{last}: " + (f"{len(b) + 1} slices, bounds {b[:6]}{'...' if len(b) > 6 else ''}"
                                                         if b else "one chain"))
                prev, start = cur, M
            last = M
        odd = [M for M in Ms if res["scan"][nm][M]["partial"] or not res["scan"][nm][M]["rows_same"]]
        say(f"A {nm:10s} N={N:6d} K={K:5d}: " + "; ".join(runs) + (f"  [irregular at M {odd[:10]}]" if odd else ""))
        say(f"  kernels: " + "; ".join(f"{M}: {','.join(v)}" for M, v in res["kernels"][nm].items()))

    # ---------------- B. combine rules ----------------
    def slices_of(base, M):
        K = mods[base].weight.shape[1]
        b = [0] + res["scan"][base][M]["bounds"] + [K]
        return list(zip(b[:-1], b[1:]))

    def parts_of(x, W, sl):
        return [T.gemm(x[:, a:e].contiguous(), W[:, a:e].contiguous(), None, CHAIN, out_f32=True) for a, e in sl]

    for nm, mod in mods.items():
        base = SCAN_BASE[nm]
        N, K = mod.weight.shape
        W, b = mod.weight, mod.bias
        res["rules"][nm] = {}
        line = []
        for M in MB:
            sl = slices_of(base, M)
            Wsl = [W[:, a:e].contiguous() for a, e in sl]
            ok = {c: True for c in TF.combos(b is not None)}
            ins = [torch.randn(M, K, device="cuda").half() * 0.05, torch.randn(M, K, device="cuda").half(),
                   (torch.randn(M, K, device="cuda") * 8).half(), real[nm][-M:].contiguous()]
            for xin in ins:
                ref = Fn.linear(xin.view(1, M, K), W, b).view(M, N)
                parts = [T.gemm(xin[:, a:e].contiguous(), w, None, CHAIN, out_f32=True) for (a, e), w in zip(sl, Wsl)]
                for c in ok:
                    if ok[c]:
                        ok[c] = bool(torch.equal(TF.combine(parts, b, *c), ref))
            xa, Wa, _ = adversarial(M, N, K, seed=M, device="cuda")
            ref = Fn.linear(xa.view(1, M, K), Wa).view(M, N)
            pa = parts_of(xa, Wa, sl)
            adv_ok = {c: bool(torch.equal(TF.combine(pa, None, c[0], 0), ref)) for c in ((0, 0), (1, 0), (2, 0))}
            for c in ok:
                ok[c] = ok[c] and adv_ok[(c[0], 0)]
            del Wa, Wsl
            match = [list(c) for c, v in ok.items() if v]
            res["rules"][nm][M] = dict(slices=len(sl), match=match)
            line.append(f"{M}:{len(sl)}s->{'/'.join(f'm{c[0]}b{c[1]}' for c in match) if match else 'NONE'}")
        say(f"B {nm:10s} rows:slices->matching rules  " + "  ".join(line))
        torch.cuda.empty_cache()

    # ---------------- C. fast kernel ----------------
    totals = {}
    for nm, mod in mods.items():
        base = SCAN_BASE[nm]
        N, K = mod.weight.shape
        W, b = mod.weight, mod.bias
        bnds = res["scan"][base][128]["bounds"]
        sk = bnds[0] if bnds else K
        regular = bnds == list(range(sk, K, sk))
        rule = res["rules"][nm][128]["match"]
        mode, bflag = (rule[0] if rule else ((0, 0) if len(bnds) < 6 else (1, 0)))
        info = dict(slice_k=sk, regular=regular, mode=mode, bflag=bflag, verified_rule=bool(rule), cfg={})
        cub128 = timed(lambda: Fn.linear(real[nm][:128].view(1, 128, K), W, b))
        info["cublas_ms"] = {128: cub128}
        for M in MC[1:]:
            info["cublas_ms"][M] = timed(lambda: Fn.linear(real[nm][:M].view(1, M, K), W, b))
        best = {}
        for cfg in TF.CONFIGS:
            if not (regular and TF.usable(cfg, N, K, sk)):
                continue
            key = "x".join(map(str, cfg))
            exact = True
            for M in MC:
                for xin in (real[nm][:M].contiguous(), torch.randn(M, K, device="cuda").half()):
                    y = TF.gemm(xin, W, b, cfg, sk, mode, bflag)
                    ref = torch.cat([Fn.linear(xin[s:s + 128].view(1, -1, K), W, b).view(-1, N)
                                     for s in range(0, M, 128)], 0)
                    exact = exact and bool(torch.equal(y, ref))
            ms = {M: timed(lambda: TF.gemm(real[nm][:M].contiguous(), W, b, cfg, sk, mode, bflag)) for M in MC}
            info["cfg"][key] = dict(exact=exact, ms=ms)
            if exact:
                for M in MC:
                    if M not in best or ms[M] < best[M][1]:
                        best[M] = (key, ms[M])
        info["best"] = best
        res["fast"][nm] = info
        res["plan"][nm] = dict(slice_k=sk, mode=mode, bflag=bflag, verified=bool(rule) and bool(best),
                               cfg={M: v[0] for M, v in best.items()})
        bt = ", ".join(f"{M}: {v[1]:.3f} ({v[0]})" for M, v in best.items()) if best else "no exact config"
        say(f"C {nm:10s} slice {sk} rule m{mode}b{bflag}{'' if rule else ' (unverified)'}  cuBLAS ms "
            + ", ".join(f"{M}: {t:.3f}" for M, t in info["cublas_ms"].items()) + f"  | fast best ms {bt}")
        for M in MC:
            totals.setdefault(M, [0.0, 0.0])
            w = 28 if nm != "lm_head" else 0
            totals[M][0] += w * (cub128 * M / 128)                  # cuBLAS, chunk by chunk (exact today)
            totals[M][1] += w * (best[M][1] if M in best else cub128 * M / 128)
    res["totals_ms_per_layer_stack"] = totals
    for M, (c, f) in totals.items():
        say(f"  28 layers' linears for {M // 128} chunk(s): cuBLAS chunk by chunk {c:.1f} ms, fast kernel "
            f"{f:.1f} ms ({c / max(f, 1e-9):.2f}x)")
    res["seconds"] = round(time.time() - t0, 1)
    res["torch"] = torch.__version__
    Path("results").mkdir(exist_ok=True)
    Path("results/splitk_probe.json").write_text(json.dumps(res, indent=1, default=str))
    Path("results/tc_fast_plan.json").write_text(json.dumps(res["plan"], indent=1))
    Path("results/splitk_probe_log.txt").write_text("\n".join(log) + "\n")
    ver = [nm for nm, p in res["plan"].items() if p["verified"]]
    say(f"VERDICT: fast exact kernel verified for {ver if ver else 'no shape'}; "
        f"6 chunks of linears {totals[768][0]:.1f} -> {totals[768][1]:.1f} ms; one chunk {totals[128][0]:.1f} -> "
        f"{totals[128][1]:.1f} ms  ({res['seconds']} s)")


if __name__ == "__main__":
    main()
