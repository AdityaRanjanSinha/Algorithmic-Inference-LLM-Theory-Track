"""Round 11 probe: can several decode streams share one pass over the weights and keep the oracle's bits?

Today each decode is its own forward. Every linear layer is then a one-row product (cuBLAS picks a
matrix-vector kernel), and a Pressure round with 4 steady streams reads the 3 GB of weights 4 times. Stacking
the 4 rows into one [4, K] matrix changes cuBLAS's kernel and flips tokens (results/exactness_probe.json).

This probe tries another call: torch.bmm / baddbmm with the weight broadcast over the batch (batch stride 0).
Each stream is then still its own one-row product inside cuBLAS's strided-batched routine. If cuBLAS runs the
same one-row code for every batch item, each row's bits equal the single-stream result, and the batch items may
share weight tiles through the L2 cache (one launch instead of B).

For each linear layer of Qwen2.5-1.5B (layers 0, 14, 27: q/k/v with bias, o, gate, up, down; and the output
head) and B = 2, 3, 4, 6, 8:
  exact: every row of the batched result equals F.linear on that row alone, bit for bit (random inputs at three
         scales and the real hidden states of a prompt)
  time:  B separate F.linear calls vs one batched call (CUDA events, median of 20)
Control: torch.matmul on a [B, K] matrix (the batching that is known to flip bits).
Also prints the kernel names of both paths for one shape.

    python tools/probe_bcast_batch.py [--out results/bcast_batch_probe.json]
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


def bcast(x, lin, B):
    """B one-row products in one strided-batched call; the weight is the same tensor for every item."""
    K = lin.weight.shape[1]
    N = lin.weight.shape[0]
    wt = lin.weight.t().unsqueeze(0).expand(B, K, N)            # batch stride 0, no copy
    xb = x.view(B, 1, K)
    if lin.bias is not None:
        return torch.baddbmm(lin.bias.view(1, 1, N).expand(B, 1, N), xb, wt).view(B, N)
    return torch.bmm(xb, wt).view(B, N)


def single(x, lin):
    """What the model does for one decode token: F.linear on a [1, 1, K] hidden state."""
    return torch.stack([F.linear(x[i].view(1, 1, -1), lin.weight, lin.bias).view(-1) for i in range(x.shape[0])])


def stacked(x, lin):
    return F.linear(x.view(1, x.shape[0], -1), lin.weight, lin.bias).view(x.shape[0], -1)


def timed(fn, reps=20):
    ts = []
    for _ in range(reps + 3):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts[3:])


@torch.inference_mode()
def real_inputs(model, dev):
    """Real inputs of every linear layer for one decode token after a short prompt (hooks on the modules)."""
    got = {}
    hooks = [m.register_forward_hook(lambda mod, inp, out, n=n: got.__setitem__(n, inp[0].detach().reshape(-1, inp[0].shape[-1])[-1:].clone()))
             for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    ids = torch.randint(1, min(20000, model.config.vocab_size), (1, 40), generator=torch.Generator().manual_seed(1)).to(dev)
    out = model(input_ids=ids, use_cache=True)
    tok = out.logits[:, -1:].argmax(-1)
    got.clear()
    model(input_ids=tok, past_key_values=out.past_key_values, use_cache=True)
    for h in hooks:
        h.remove()
    return got


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/bcast_batch_probe.json")
    args = ap.parse_args()
    from bench.run_practice import load_target
    model, _ = load_target("cuda")
    dev = "cuda"
    layers = model.model.layers
    names = []
    for li in (0, 14, 27):
        for part in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            names.append(f"model.layers.{li}.{part}")
    names.append("lm_head")
    mods = dict(model.named_modules())
    real = real_inputs(model, dev)
    g = torch.Generator(device=dev).manual_seed(0)
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "shapes": []}
    print(f"{'layer':32s} {'shape':>14s}  " + "  ".join(f"B={B}: exact / stack / ms 1x{B} -> batched" for B in (2, 4, 8)))
    for name in names:
        lin = mods[name]
        N, K = lin.weight.shape
        row = {"name": name, "N": N, "K": K, "B": {}}
        for B in (2, 3, 4, 6, 8):
            ok_b = ok_s = True
            inputs = [torch.randn(B, K, generator=g, device=dev, dtype=lin.weight.dtype) * s for s in (0.05, 1.0, 8.0)]
            if name in real:
                r = real[name].to(lin.weight.dtype)
                inputs.append(r.expand(B, K) * torch.linspace(0.5, 1.5, B, device=dev, dtype=r.dtype).view(B, 1))
            for x in inputs:
                ref = single(x, lin)
                ok_b &= bool(torch.equal(bcast(x, lin, B), ref))
                ok_s &= bool(torch.equal(stacked(x, lin), ref))
            x = inputs[1]
            t1 = timed(lambda: [F.linear(x[i].view(1, 1, -1), lin.weight, lin.bias) for i in range(B)])
            tb = timed(lambda: bcast(x, lin, B))
            row["B"][B] = dict(exact_bcast=ok_b, exact_stacked=ok_s, ms_separate=round(t1, 4), ms_bcast=round(tb, 4))
        res["shapes"].append(row)
        cells = []
        for B in (2, 4, 8):
            r = row["B"][B]
            cells.append(f"{'EXACT' if r['exact_bcast'] else 'diff '} / {'exact' if r['exact_stacked'] else 'diff '} / "
                         f"{r['ms_separate']:.3f} -> {r['ms_bcast']:.3f}")
        print(f"{name:32s} {str((N, K)):>14s}  " + "  ".join(cells), flush=True)

    # kernel names for one MLP shape and the head, both paths
    from torch.profiler import ProfilerActivity, profile
    kern = {}
    for name in ("model.layers.0.mlp.gate_proj", "model.layers.0.self_attn.q_proj", "lm_head"):
        lin = mods[name]
        x = torch.randn(4, lin.weight.shape[1], device=dev, dtype=lin.weight.dtype)
        for label, fn in (("single", lambda: single(x, lin)), ("bcast", lambda: bcast(x, lin, 4))):
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                fn()
                torch.cuda.synchronize()
            kern[f"{name} {label}"] = sorted({e.name[:110] for e in prof.events() if e.device_type.name == "CUDA"})
    res["kernels"] = kern
    for k, v in kern.items():
        print(k, "->", v)
    all_b = {B: all(r["B"][B]["exact_bcast"] for r in res["shapes"]) for B in (2, 3, 4, 6, 8)}
    res["all_exact_bcast"] = all_b
    print("broadcast-batched exact for every shape:", all_b)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
