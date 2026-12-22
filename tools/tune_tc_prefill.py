"""T4 (round 18): tune and time the faster exact tensor-core product (dotc/tc_prefill.py).

For q, o, gate, up, down and the output head, with the round-17 slices and rule (dotc/tc_fast_plan.json):
  1. every tile configuration at 128-768 rows: bit-exact against cuBLAS chunk by chunk (real hidden states and
     random inputs)? time per call;
  2. one layer's seven products for n chunks inside a CUDA graph (as the engine would run them): cuBLAS chunk by
     chunk (today, exact) vs our kernel over all n chunks at once with each shape's best exact configuration
     (k and v stay on cuBLAS chunk by chunk), and cuBLAS over all rows at once (not exact; the speed to aim for).
Writes dotc/tc_prefill_tune.json ({shape: {rows: [BM, BN, WM, WN]}}) and results/tc_prefill_tune*.

    python tools/tune_tc_prefill.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROWS = (128, 256, 384, 512, 640, 768)


def timed(fn, reps=25):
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


def graph_ms(fn, reps=25):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return timed(g.replay, reps)


@torch.inference_mode()
def main():
    from bench.run_practice import load_target
    from dotc import tc_prefill as P
    t0 = time.time()
    log = []

    def say(s):
        print(s, flush=True)
        log.append(s)

    plan = P.load_plan()
    say(f"plan (verified serial rules from round 17): " + ", ".join(f"{k}: slice {v['slice_k']} b{v['bflag']}"
                                                                     for k, v in plan.items()))
    model, _ = load_target("cuda")
    L = model.model.layers[14]
    mods = {"q_proj": L.self_attn.q_proj, "k_proj": L.self_attn.k_proj, "v_proj": L.self_attn.v_proj,
            "o_proj": L.self_attn.o_proj, "gate_proj": L.mlp.gate_proj, "up_proj": L.mlp.up_proj,
            "down_proj": L.mlp.down_proj, "lm_head": model.lm_head}
    acts, hooks = {}, []
    for nm, mod in mods.items():
        hooks.append(mod.register_forward_hook(lambda m, i, o, nm=nm: acts.setdefault(nm, []).append(
            i[0].reshape(-1, i[0].shape[-1]).clone())))
    ids = torch.randint(1, model.config.vocab_size, (768,), generator=torch.Generator().manual_seed(7)).tolist()
    cache = None
    for s in range(0, 768, 128):
        out = model(input_ids=torch.tensor([ids[s:s + 128]], device="cuda"), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
    for h in hooks:
        h.remove()
    del cache, out
    real = {nm: torch.cat(v, 0).half().contiguous() for nm, v in acts.items()}
    res = {"shapes": {}, "layer": {}}
    tune = {}

    def chunked(xin, W, b):
        N, K = W.shape
        return torch.cat([Fn.linear(xin[s:s + 128].view(1, -1, K), W, b).view(-1, N) for s in range(0, xin.shape[0], 128)])

    for nm, p in plan.items():
        mod = mods[nm]
        W, b = mod.weight, mod.bias
        N, K = W.shape
        info = {"cublas_chunked_ms": {}, "cublas_bulk_ms": {}, "cfg": {}}
        for M in ROWS:
            x = real[nm][:M].contiguous()
            info["cublas_chunked_ms"][M] = timed(lambda: chunked(x, W, b))
            info["cublas_bulk_ms"][M] = timed(lambda: Fn.linear(x.view(1, M, K), W, b))
        best = {}
        for cfg in P.CONFIGS:
            if not P.usable(cfg, N, K, p["slice_k"]):
                continue
            key = "x".join(map(str, cfg))
            exact, ms = True, {}
            for M in ROWS:
                for xin in (real[nm][:M].contiguous(), torch.randn(M, K, device="cuda").half()):
                    exact = exact and bool(torch.equal(P.gemm(xin, W, b, cfg, p["slice_k"], p["bflag"]),
                                                       chunked(xin, W, b)))
                x = real[nm][:M].contiguous()
                ms[M] = timed(lambda: P.gemm(x, W, b, cfg, p["slice_k"], p["bflag"]))
                if exact and (M not in best or ms[M] < best[M][1]):
                    best[M] = (cfg, ms[M])
            info["cfg"][key] = dict(exact=exact, ms=ms)
            if not exact:
                say(f"   {nm} {key}: NOT EXACT")
        info["best"] = {M: ("x".join(map(str, c)), t) for M, (c, t) in best.items()}
        tune[nm] = {str(M): list(c) for M, (c, _) in best.items()}
        res["shapes"][nm] = info
        say(f"{nm:10s} ms by rows: " + "  ".join(
            f"{M}: cuBLAS chunked {info['cublas_chunked_ms'][M]:.3f} / bulk {info['cublas_bulk_ms'][M]:.3f} / ours "
            + (f"{best[M][1]:.3f}" if M in best else "-") for M in ROWS))
        torch.cuda.empty_cache()

    # one layer's seven products for n chunks, in CUDA graphs
    layer = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    for M in ROWS:
        xs = {nm: real[nm][:M].contiguous() for nm in layer}
        outs = {nm: torch.empty(M, mods[nm].weight.shape[0], dtype=torch.float16, device="cuda") for nm in layer}

        def run_cublas_chunked():
            for nm in layer:
                W, b = mods[nm].weight, mods[nm].bias
                K = W.shape[1]
                for s in range(0, M, 128):
                    outs[nm][s:s + 128] = Fn.linear(xs[nm][s:s + 128].view(1, -1, K), W, b).view(-1, W.shape[0])

        def run_bulk():
            for nm in layer:
                W, b = mods[nm].weight, mods[nm].bias
                outs[nm].copy_(Fn.linear(xs[nm].view(1, M, W.shape[1]), W, b).view(M, -1))

        def run_ours():
            for nm in layer:
                W, b = mods[nm].weight, mods[nm].bias
                if nm in tune and str(M) in tune[nm]:
                    p = plan[nm]
                    P.gemm(xs[nm], W, b, tuple(tune[nm][str(M)]), p["slice_k"], p["bflag"], out=outs[nm])
                else:
                    K = W.shape[1]
                    for s in range(0, M, 128):
                        outs[nm][s:s + 128] = Fn.linear(xs[nm][s:s + 128].view(1, -1, K), W, b).view(-1, W.shape[0])

        r = dict(cublas_chunked=graph_ms(run_cublas_chunked), cublas_bulk=graph_ms(run_bulk), ours=graph_ms(run_ours))
        res["layer"][M] = r
        say(f"layer products, {M // 128} chunk(s), CUDA graph ms: cuBLAS chunk by chunk {r['cublas_chunked']:.3f}, "
            f"ours {r['ours']:.3f} ({r['cublas_chunked'] / r['ours']:.2f}x), cuBLAS all rows (not exact) "
            f"{r['cublas_bulk']:.3f}")
    res["seconds"] = round(time.time() - t0, 1)
    res["torch"] = torch.__version__
    P.TUNE_FILE.write_text(json.dumps(tune, indent=1))
    Path("results").mkdir(exist_ok=True)
    Path("results/tc_prefill_tune.json").write_text(json.dumps(res, indent=1, default=str))
    (Path("results") / "tc_prefill_tune_dotc.json").write_text(json.dumps(tune, indent=1))
    Path("results/tc_prefill_tune_log.txt").write_text("\n".join(log) + "\n")
    l6, l1 = res["layer"][768], res["layer"][128]
    say(f"VERDICT: 6 chunks per layer {l6['cublas_chunked']:.3f} -> {l6['ours']:.3f} ms "
        f"({l6['cublas_chunked'] / l6['ours']:.2f}x); 1 chunk {l1['cublas_chunked']:.3f} -> {l1['ours']:.3f} ms; "
        f"all exact configs used ({res['seconds']} s)")


if __name__ == "__main__":
    main()
