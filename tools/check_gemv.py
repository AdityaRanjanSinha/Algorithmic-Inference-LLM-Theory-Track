"""T4 check of the multi-row decode kernel (dotc/gemv.py) after tools/gemv_family.py has written dotc/gemv_params.json.

For every projection of Qwen2.5-1.5B (layers 0, 14, 27 and the output head) and B = 1..8 input rows:
  exact: every row equals F.linear on that row alone ([1, 1, K], what the single-stream decode computes), bit for
         bit, for random inputs at three scales and for real hidden states of a prompt;
  time:  one kernel call for B rows vs B separate F.linear calls (CUDA events, median of 20).
Then the whole batched decode (dotc/bdecode.check_bdecode with the kernel) and its time vs single decodes.

    python tools/check_gemv.py [--out results/gemv_check.json]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def timed(fn, reps=20):
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/gemv_check.json")
    args = ap.parse_args()
    from bench.run_practice import load_target
    from dotc import gemv
    assert gemv.available(), "no dotc/gemv_params.json (run tools/gemv_family.py on the probe data first)"
    model, _ = load_target("cuda")
    res = {"params": {f"{k}": v for k, v in gemv._TABLE.items()}, "shapes": {}}
    # real hidden states: inputs of every projection while the model reads a prompt, one token at a time
    acts = {}
    hooks = []
    layers = model.model.layers
    named = [(f"L{i}.{n}", getattr(layers[i].self_attn if n.endswith(("q_proj", "k_proj", "v_proj", "o_proj"))
                                    else layers[i].mlp, n)) for i in (0, 14, 27)
             for n in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")]
    named.append(("lm_head", model.lm_head))
    for nm, mod in named:
        hooks.append(mod.register_forward_hook(lambda m, i, o, nm=nm: acts.setdefault(nm, []).append(i[0].reshape(-1, i[0].shape[-1])[-1:].clone())))
    ids = torch.randint(1, model.config.vocab_size, (1, 128), generator=torch.Generator().manual_seed(3)).cuda()
    out = model(input_ids=ids, use_cache=True)
    cache = out.past_key_values
    t = out.logits[:, -1:].argmax(-1)
    for _ in range(8):
        out = model(input_ids=t, past_key_values=cache, use_cache=True)
        cache, t = out.past_key_values, out.logits[:, -1:].argmax(-1)
    for h in hooks:
        h.remove()
    for nm, mod in named:
        N, K = mod.weight.shape
        P = gemv._TABLE.get((N, K, mod.bias is not None))
        if P is None:
            res["shapes"][nm] = "no parameter set"
            continue
        real = torch.cat(acts[nm][-8:], 0).half()
        g = torch.Generator(device="cuda").manual_seed(0)
        rnd = [torch.randn(8, K, generator=g, device="cuda").half() * s for s in (0.05, 1.0, 8.0)]
        bad, times = {}, {}
        for B in range(1, 9):
            nb = 0
            for x in rnd + [real]:
                x = x[:B].contiguous()
                y = gemv.gemv(x, mod.weight, mod.bias, P)
                ref = torch.cat([F.linear(x[b:b + 1].view(1, 1, -1), mod.weight, mod.bias).view(1, -1) for b in range(B)])
                nb += int((y != ref).sum())
            bad[B] = nb
            if B in (1, 2, 4, 8):
                x = rnd[1][:B].contiguous()
                times[B] = dict(kernel=round(timed(lambda: gemv.gemv(x, mod.weight, mod.bias, P)), 4),
                                singles=round(timed(lambda: [F.linear(x[b:b + 1].view(1, 1, -1), mod.weight, mod.bias)
                                                             for b in range(B)]), 4))
        # launch settings: rows per program x warps, for 4 and 8 input rows (same order, only speed changes)
        tune = {}
        if nm.startswith("L0.") or nm == "lm_head":
            for B in (4, 8):
                x = rnd[1][:B].contiguous()
                best = None
                for bn in (4, 8, 16, 32, 64):
                    for nw in (2, 4, 8):
                        try:
                            ms = timed(lambda: gemv.gemv(x, mod.weight, mod.bias, P, block_n=bn, num_warps=nw), reps=10)
                        except Exception:
                            continue
                        if best is None or ms < best[0]:
                            best = (ms, bn, nw)
                if best is not None:
                    tune[f"{N},{K},{B}"] = [best[1], best[2]]
                    times[f"best{B}"] = dict(kernel=round(best[0], 4), block_n=best[1], warps=best[2])
            res.setdefault("tune", {}).update(tune)
        res["shapes"][nm] = dict(N=N, K=K, mismatches_by_B=bad, ms=times)
        print(f"{nm:16s} N={N:6d} K={K:5d} mismatching outputs by B: {bad}  time {times}", flush=True)
    if res.get("tune"):                     # use the fastest settings for the rest of this check
        gemv._TUNE.update({tuple(int(v) for v in k.split(",")): tuple(c) for k, c in res["tune"].items()})
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).with_name("gemv_tune.json").write_text(json.dumps(res["tune"], indent=1))
        gemv.TUNE_FILE.write_text(json.dumps(res["tune"], indent=1))      # used by later runs on this machine
    # whole batched decode
    from dotc.bdecode import BatchedDecode, check_bdecode
    from dotc.model_ops import RealExecutor
    ex = RealExecutor(model, "cuda")
    whole = {}
    for B in (2, 4, 8):
        bd = BatchedDecode(model, "cuda", B, ex.seg1, linear=gemv.linear, capture=True)
        whole[B] = check_bdecode(model, "cuda", bd, steps=6)
        print(f"whole batched decode B={B}: {whole[B]}", flush=True)
    res["whole"] = {str(k): v for k, v in whole.items()}
    res["build_status"] = {k: v for k, v in ex.graph_status.items() if k.startswith("bdecode")}
    print("executor build:", res["build_status"])
    if ex.bdecode_ok:                       # one round of B streams: one after another vs one batched pass
        caches, toks = [], []
        for j in range(8):
            c = ex.new_cache()
            ids = torch.randint(1, model.config.vocab_size, (300,)).tolist()
            for s0 in range(0, 300, 128):
                c, tk = ex.prefill(c, ids[s0:s0 + 128], final=s0 + 128 >= 300)
            caches.append(c)
            toks.append(tk)
        rounds = {}
        for B in (2, 4, 8):
            one = timed(lambda: [ex.decode(caches[b], toks[b]) for b in range(B)], reps=5)
            batched = timed(lambda: ex.decode_multi([(caches[b], toks[b]) for b in range(B)]), reps=5)
            rounds[B] = dict(one_by_one=round(one, 2), batched=round(batched, 2))
            print(f"decode round of {B} streams: one by one {one:.1f} ms, one batched pass {batched:.1f} ms", flush=True)
        res["rounds"] = rounds
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
