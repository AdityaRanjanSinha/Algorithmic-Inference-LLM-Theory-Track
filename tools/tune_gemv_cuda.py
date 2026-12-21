"""T4 tuning and check of the CUDA multi-row decode kernel (dotc/gemv_cuda.py, round 14).

For every projection shape of Qwen2.5-1.5B and B = 2..8 input rows it tries every launch setting
(lanes per thread G, threads per block, steps loaded ahead) and keeps the fastest one that is exact:
  exact: float32 sums equal the Triton kernel's (dotc/gemv.py, checked on the T4 in round 13) bit for bit, and the
         fp16 outputs equal F.linear on each row alone ([1, 1, K], what the single-stream decode computes);
  time:  10 calls captured in a CUDA graph (how the batched decode runs them), median of 7 replays.
The winners are then checked again on layers 0, 14 and 27 and the output head, with random inputs at three scales
and real hidden states of a prompt. Entries that pass are written to dotc/gemv_cuda_tune.json (used from then on
by dotc/gemv.linear) and results/gemv_cuda_tune.json; the log compares them with the Triton kernel and with B
separate F.linear calls.

    python tools/tune_gemv_cuda.py [--quick]
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def graph_time(fn, calls=10, reps=7):
    """ms per call of fn, run as `calls` back-to-back launches inside one CUDA graph."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(calls):
            fn()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / calls)
    del g
    return statistics.median(ts)


def singles(x, mod):
    return torch.cat([F.linear(x[b:b + 1].view(1, 1, -1), mod.weight, mod.bias).view(1, -1) for b in range(x.shape[0])])


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer launch settings (for a fast look)")
    ap.add_argument("--out", default="results/gemv_cuda_tune.json")
    args = ap.parse_args()
    from bench.run_practice import load_target
    from dotc import gemv, gemv_cuda
    assert gemv.available(), "no dotc/gemv_params.json"
    assert gemv_cuda.available(), "NVRTC kernel loading not available in this PyTorch"
    t_start = time.time()
    model, _ = load_target("cuda")
    layers = model.model.layers
    named = [(f"L{i}.{n}", getattr(layers[i].self_attn if n in ("q_proj", "k_proj", "v_proj", "o_proj") else layers[i].mlp, n))
             for i in (0, 14, 27) for n in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")]
    named.append(("lm_head", model.lm_head))
    # real hidden states: inputs of every projection while the model reads a prompt and decodes 8 tokens
    acts, hooks = {}, []
    for nm, mod in named:
        hooks.append(mod.register_forward_hook(
            lambda m, i, o, nm=nm: acts.setdefault(nm, []).append(i[0].reshape(-1, i[0].shape[-1])[-1:].clone())))
    ids = torch.randint(1, model.config.vocab_size, (1, 128), generator=torch.Generator().manual_seed(3)).cuda()
    out = model(input_ids=ids, use_cache=True)
    cache, t = out.past_key_values, out.logits[:, -1:].argmax(-1)
    for _ in range(8):
        out = model(input_ids=t, past_key_values=cache, use_cache=True)
        cache, t = out.past_key_values, out.logits[:, -1:].argmax(-1)
    for h in hooks:
        h.remove()
    del cache, out

    Gs, NTs, UNRs = ((4, 8), (32, 64, 128), (2, 4)) if args.quick else ((2, 4, 8), (32, 64, 128), (2, 4, 8))
    tune_mods = {nm: mod for nm, mod in named if nm.startswith("L14.") or nm == "lm_head"}
    seen, tune, report = set(), {}, {}
    g = torch.Generator(device="cuda").manual_seed(0)
    for nm, mod in tune_mods.items():
        N, K = mod.weight.shape
        key = (N, K, mod.bias is not None)
        if key in seen:
            continue
        seen.add(key)
        P = gemv._TABLE.get(key)
        if P is None or not gemv_cuda.supported(P):
            report[nm] = "no supported parameter set"
            continue
        xs = torch.randn(8, K, generator=g, device="cuda").half()
        for B in range(2, 9):
            x = xs[:B].contiguous()
            ref32 = gemv.gemv(x, mod.weight, mod.bias, P, out_f32=True)
            ref16 = singles(x, mod)
            rows = []
            for cfg in itertools.product(Gs, NTs, UNRs):
                if not gemv_cuda.config_ok(P, K, B, *cfg):
                    continue
                try:
                    y32 = gemv_cuda.gemv(x, mod.weight, mod.bias, P, cfg, out_f32=True)
                    y16 = gemv_cuda.gemv(x, mod.weight, mod.bias, P, cfg)
                except Exception as e:                       # pragma: no cover - compile/launch problem
                    rows.append(dict(cfg=cfg, error=str(e)[:200]))
                    continue
                exact = bool(torch.equal(y32, ref32)) and bool(torch.equal(y16, ref16))
                ms = graph_time(lambda: gemv_cuda.gemv(x, mod.weight, mod.bias, P, cfg))
                rows.append(dict(cfg=cfg, exact=exact, ms=round(ms, 4)))
            ok = [r for r in rows if r.get("exact")]
            t_triton = graph_time(lambda: gemv.gemv(x, mod.weight, mod.bias, P))
            t_single = graph_time(lambda: singles(x, mod))
            t_one = graph_time(lambda: F.linear(x[:1].view(1, 1, -1), mod.weight, mod.bias))
            best = min(ok, key=lambda r: r["ms"]) if ok else None
            report[f"{nm} B={B}"] = dict(best=best, triton_ms=round(t_triton, 4), singles_ms=round(t_single, 4),
                                         one_row_cublas_ms=round(t_one, 4), inexact=[r["cfg"] for r in rows if r.get("exact") is False],
                                         errors=[r for r in rows if "error" in r][:3], all=rows)
            print(f"{nm:14s} B={B}  cuda best {best['ms'] if best else None} ms {best['cfg'] if best else ''}  "
                  f"triton {t_triton:.4f}  {B} x cuBLAS {t_single:.4f}  (1 row cuBLAS {t_one:.4f})  "
                  f"inexact settings: {len(report[f'{nm} B={B}']['inexact'])}", flush=True)
            if best is not None and best["ms"] < t_triton:
                tune[f"{N},{K},{B}"] = list(best["cfg"])
    # second check of the winners: every named layer, three input scales and real hidden states, B = 2..8
    bad = {}
    for nm, mod in named:
        N, K = mod.weight.shape
        P = gemv._TABLE.get((N, K, mod.bias is not None))
        real = torch.cat(acts[nm][-8:], 0).half()
        rnd = [torch.randn(8, K, generator=g, device="cuda").half() * s for s in (0.05, 1.0, 8.0)]
        for B in range(2, 9):
            cfg = tune.get(f"{N},{K},{B}")
            if cfg is None:
                continue
            for x in rnd + [real]:
                x = x[:B].contiguous()
                y = gemv_cuda.gemv(x, mod.weight, mod.bias, P, tuple(cfg))
                nb = int((y != singles(x, mod)).sum())
                if nb:
                    bad.setdefault(f"{N},{K},{B}", []).append((nm, nb))
    for k in bad:
        tune.pop(k, None)
    print("second check, mismatching outputs:", bad or "none", flush=True)
    res = dict(tune=tune, second_check_failures=bad, report=report, seconds=round(time.time() - t_start, 1),
               torch=torch.__version__)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    gemv.CUDA_TUNE_FILE.write_text(json.dumps(tune, indent=1))
    print(f"wrote {args.out} and {gemv.CUDA_TUNE_FILE} ({len(tune)} entries) in {res['seconds']} s")
    # one decode round of B streams, as the engine would run it, with the new kernel in the batched pass
    gemv.load_cuda_tune(tune)
    torch.cuda.empty_cache()               # the build sizes its graph memory from what is free
    from dotc.bdecode import BatchedDecode, check_bdecode
    from dotc.model_ops import RealExecutor
    ex = RealExecutor(model, "cuda")
    for B in (2, 4, 8):
        bd = BatchedDecode(model, "cuda", B, ex.seg1, linear=gemv.linear, capture=True)
        print(f"whole batched decode B={B}: {check_bdecode(model, 'cuda', bd, steps=6)}", flush=True)
    print("executor build:", {k: v for k, v in ex.graph_status.items() if k.startswith("bdecode")}, flush=True)


if __name__ == "__main__":
    main()
