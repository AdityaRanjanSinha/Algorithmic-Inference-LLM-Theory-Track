"""Round 11 probe: can several 128-token prefill chunks share ONE forward pass and keep the oracle's bits?

Why it could work. The oracle prefills a prompt in 128-token chunks, one forward per chunk. Inside a chunk,
every linear layer is a matrix product with M = 128 rows. In a matrix product each output row is computed from
its own input row only, and cuBLAS's tensor-core kernels add up the K products of one output in a fixed order
(a chain of 8-wide steps) that does not depend on how many rows there are, unless cuBLAS switches to a kernel
that splits K between thread blocks ("split-K"). So a product over 256 or 768 rows may give every row exactly
the bits it gets in its own 128-row product. If so, a forward pass can carry several chunks (of one prompt or
of several prompts): the linear layers run once over all rows (weights read once, the GPU better filled), and
attention runs chunk by chunk with exactly the oracle's shapes (each chunk sees the cache of the chunks before
it). Earlier probes only compared 8 or 128 rows against ONE row (a decode), which is a different kernel family
and does flip bits (results/batch_probe_log.txt).

Parts
  A  linear layers: for q/k/v (with bias), o, gate, up, down (layers 0, middle, last) and the output head,
     is every row of F.linear over M rows bit-identical to the oracle's 128-row (or m-row) call?
     M = 256, 384, 512, 768, 1024; partial chunks m = 1..127 (alone vs inside a bigger call); the head's
     last row computed from the last 2-64 rows only. Real hidden states of a prompt, plus random inputs.
  B  RMSNorm over many rows vs per 128-row slice (its mean is a reduction whose split may depend on M).
  C  whole forward: one pass over several chunks (norms per slice, attention per chunk) vs the oracle's
     chunk-by-chunk forward: every layer's K/V cache and the last row's logits, bit for bit.
     C1 one 768-token prompt in one pass; C2 two prompts (768 + 300) in one pass; C3 768 in 3 passes of 2
     chunks; C4 = C1 with whole-pass norms; C5 = C1 with per-slice linears (control: must be exact).
  D  time: F.linear at M = 128 vs M = 256..1024 per shape (CUDA events), and the whole forward of C1/C3 vs
     the oracle's chunk loop (eager, so launch overhead is included in both).
  E  which cuBLAS kernels run at M = 59, 128 and 768 (a "splitK" or "sliced" name means a split sum).

    python tools/probe_multichunk.py --out results/multichunk_probe.json
    python tools/probe_multichunk.py --cpu-smoke      # tiny random model on CPU: plumbing only
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import DynamicCache  # noqa: E402
from transformers.masking_utils import create_causal_mask  # noqa: E402
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, eager_attention_forward  # noqa: E402

PARTS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


# ------------------------------------------------------------------------------------------- the oracle
@torch.inference_mode()
def oracle_prefill(model, ids, chunk=128):
    """The oracle's prefill: one forward per 128-token chunk. Returns (cache, last-row logits)."""
    cache, logits = None, None
    for s in range(0, len(ids), chunk):
        x = torch.tensor([ids[s:s + chunk]], device=model.device)
        out = model(input_ids=x, past_key_values=cache, use_cache=True)
        cache, logits = out.past_key_values, out.logits[:, -1, :]
    return cache, logits


def shell_cache(model, past):
    """A cache that only reports a length (for building the mask of a chunk at `past` tokens of context)."""
    if past == 0:
        return DynamicCache(config=model.config)
    cfg = model.config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    z = torch.zeros(1, cfg.num_key_value_heads, 1, hd, dtype=model.dtype, device=model.device)
    z = z.expand(1, cfg.num_key_value_heads, past, hd)
    return DynamicCache(ddp_cache_data=[(z, z)] * cfg.num_hidden_layers)


# --------------------------------------------------------------------------------- the multi-chunk forward
@torch.inference_mode()
def multi_forward(model, pieces, slice_norm=True, slice_linear=False):
    """One forward over several chunks. pieces: list of dict(cache=DynamicCache, ids=list, start=int), in the
    order the oracle would run them (chunks of one prompt consecutive and in order). Every linear runs once over
    all rows (unless slice_linear); norms run per chunk (unless slice_norm=False); attention runs per chunk with
    the mask the oracle builds for that chunk. Returns the last-row logits of every piece ([1, V] each)."""
    core, cfg = model.model, model.config
    dev = model.device
    ns = [len(p["ids"]) for p in pieces]
    offs = [sum(ns[:j]) for j in range(len(ns))]
    R = sum(ns)
    sl = [slice(o, o + n) for o, n in zip(offs, ns)]
    ids = torch.tensor([[t for p in pieces for t in p["ids"]]], device=dev)
    pos = torch.tensor([[p["start"] + i for p in pieces for i in range(len(p["ids"]))]], device=dev)
    attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(cfg._attn_implementation, eager_attention_forward)
    embeds = core.embed_tokens(ids)
    cos, sin = core.rotary_emb(embeds, pos)
    masks = [create_causal_mask(config=cfg, inputs_embeds=embeds[:, s], attention_mask=None,
                                past_key_values=shell_cache(model, p["start"]), position_ids=pos[:, s])
             for p, s in zip(pieces, sl)]

    def norm(mod, x):
        if not slice_norm:
            return mod(x)
        return torch.cat([mod(x[:, s].contiguous()) for s in sl], dim=1)

    def lin(mod, x):
        if not slice_linear:
            return mod(x)
        return torch.cat([mod(x[:, s].contiguous()) for s in sl], dim=1)

    h = embeds
    for layer in core.layers[: cfg.num_hidden_layers]:
        attn = layer.self_attn
        x = norm(layer.input_layernorm, h)
        shape = (1, R, -1, attn.head_dim)
        q = lin(attn.q_proj, x).view(shape).transpose(1, 2)
        k = lin(attn.k_proj, x).view(shape).transpose(1, 2)
        v = lin(attn.v_proj, x).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        out = torch.empty(1, R, q.shape[1], attn.head_dim, dtype=q.dtype, device=dev)
        for p, s, m in zip(pieces, sl, masks):
            kk, vv = p["cache"].update(k[:, :, s], v[:, :, s], attn.layer_idx)
            o, _ = attn_fn(attn, q[:, :, s], kk, vv, m, dropout=0.0, scaling=attn.scaling,
                           sliding_window=attn.sliding_window, position_ids=pos[:, s], use_cache=True)
            out[:, s] = o
        a = lin(attn.o_proj, out.reshape(1, R, -1).contiguous())
        h = h + a
        r = h
        x = norm(layer.post_attention_layernorm, h)
        mlp = layer.mlp
        x = lin(mlp.down_proj, mlp.act_fn(lin(mlp.gate_proj, x)) * lin(mlp.up_proj, x))
        h = r + x
    res = []
    for s in sl:       # the oracle runs the head over all rows of a chunk; take the last row of each piece
        hs = core.norm(h[:, s].contiguous())
        res.append(model.lm_head(hs)[:, -1, :])
    return res


def caches_equal(a, b):
    for la, lb in zip(a.layers, b.layers):
        if not (torch.equal(la.keys, lb.keys) and torch.equal(la.values, lb.values)):
            return False
    return len(a.layers) == len(b.layers)


# ------------------------------------------------------------------------------------------------ Part A
@torch.inference_mode()
def chunk_inputs(model, ids, layers):
    """The inputs every linear of the given layers (and the head) receives in each 128-token chunk of the
    oracle's prefill. Returns {name: [x_chunk0 [1,n0,K], x_chunk1, ...]}."""
    mods = dict(model.named_modules())
    got, hooks = {}, []
    names = [f"model.layers.{i}.{p}" for i in layers for p in PARTS] + ["lm_head"]
    for nm in names:
        hooks.append(mods[nm].register_forward_pre_hook(
            lambda m, a, nm=nm: got.setdefault(nm, []).append(a[0].detach().clone())))
    oracle_prefill(model, ids)
    for h in hooks:
        h.remove()
    return names, mods, got


def row_mismatch(a, b):
    """(rows that differ, elements that differ) between two [1, M, N] results."""
    d = (a != b).reshape(-1, a.shape[-1])
    return int(d.any(-1).sum()), int(d.sum())


@torch.inference_mode()
def part_a(model, dev, ids, layers, smoke):
    names, mods, got = chunk_inputs(model, ids, layers)
    g = torch.Generator(device=dev).manual_seed(0)
    out = {}
    big_list = (256, 384) if smoke else (256, 384, 512, 768, 1024)
    partials = (1, 2, 7, 33, 59, 100, 127) if smoke else (1, 2, 3, 7, 8, 16, 31, 33, 59, 64, 65, 100, 127)
    for nm in names:
        lin = mods[nm]
        K = lin.weight.shape[1]
        real = torch.cat(got[nm], dim=1)                    # [1, 768, K] from the 6 chunks
        sets = {"real": real}
        for sc in (0.05, 1.0, 4.0):
            sets[f"randn x{sc}"] = (torch.randn(1, 1024, K, generator=g, device=dev) * sc).to(lin.weight.dtype)
        row = {"N": lin.weight.shape[0], "K": K, "big": {}, "partial_alone": {}, "partial_in_big": {}, "head_tail": {}}
        for label, X in sets.items():
            ref128 = [F.linear(X[:, c * 128:(c + 1) * 128], lin.weight, lin.bias) for c in range(X.shape[1] // 128)]
            for M in big_list:
                if M > X.shape[1]:
                    continue
                Y = F.linear(X[:, :M], lin.weight, lin.bias)
                bad = row_mismatch(Y, torch.cat(ref128[: M // 128], dim=1))
                row["big"].setdefault(M, [0, 0])
                row["big"][M] = [row["big"][M][0] + bad[0], row["big"][M][1] + bad[1]]
            for m in partials:
                ref_m = F.linear(X[:, 128:128 + m], lin.weight, lin.bias)        # the oracle's partial chunk
                alone = row_mismatch(ref128[1][:, :m], ref_m)                   # same rows from the 128-row call
                inbig = row_mismatch(F.linear(X[:, :128 + m], lin.weight, lin.bias)[:, 128:], ref_m)
                for key, bad in (("partial_alone", alone), ("partial_in_big", inbig)):
                    row[key].setdefault(m, [0, 0])
                    row[key][m] = [row[key][m][0] + bad[0], row[key][m][1] + bad[1]]
            if nm == "lm_head":
                for t in (2, 4, 8, 16, 32, 64):
                    Y = F.linear(X[:, 128 - t:128], lin.weight, lin.bias)[:, -1:]
                    bad = row_mismatch(Y, ref128[0][:, -1:])
                    row["head_tail"].setdefault(t, [0, 0])
                    row["head_tail"][t] = [row["head_tail"][t][0] + bad[0], row["head_tail"][t][1] + bad[1]]
        out[nm] = row
        big = " ".join(f"M{M}:{'ok' if v[0] == 0 else v[0]}" for M, v in row["big"].items())
        pa = " ".join(f"{m}:{'ok' if v[0] == 0 else 'x'}" for m, v in row["partial_alone"].items())
        pb = " ".join(f"{m}:{'ok' if v[0] == 0 else 'x'}" for m, v in row["partial_in_big"].items())
        print(f"{nm:34s} N={row['N']:6d} K={K:5d} | rows {big} | partial m vs 128-call {pa} | m inside 128+m {pb}",
              flush=True)
        if row["head_tail"]:
            print("   head, last row from the last t rows only:",
                  " ".join(f"t{t}:{'ok' if v[0] == 0 else 'x'}" for t, v in row["head_tail"].items()))
    return out


# ------------------------------------------------------------------------------------------------ Part B
@torch.inference_mode()
def part_b(model, dev, ids):
    names, mods, got = chunk_inputs(model, ids, [0])
    x = torch.cat(got["model.layers.0.self_attn.q_proj"], dim=1)      # normed already; use a fresh hidden state
    norm = model.model.layers[0].input_layernorm
    g = torch.Generator(device=dev).manual_seed(3)
    res = {}
    for label, X in (("hidden-like", (torch.randn(1, 1024, x.shape[-1], generator=g, device=dev) * 3).to(x.dtype)),
                     ("real", x)):
        ref = [norm(X[:, c * 128:(c + 1) * 128]) for c in range(X.shape[1] // 128)]
        for M in (256, 768):
            if M <= X.shape[1]:
                res[f"{label} M{M}"] = row_mismatch(norm(X[:, :M]), torch.cat(ref[: M // 128], dim=1))[0]
        res[f"{label} 128+59"] = row_mismatch(norm(X[:, :187])[:, 128:], norm(X[:, 128:187]))[0]
    print("Part B, RMSNorm rows that differ (whole pass vs per chunk):", res)
    return res


# ------------------------------------------------------------------------------------------------ Part C
@torch.inference_mode()
def part_c(model, dev, smoke):
    vocab = model.config.vocab_size
    g = torch.Generator().manual_seed(11)
    A = torch.randint(1, vocab, (768 if not smoke else 300,), generator=g).tolist()
    B = torch.randint(1, vocab, (300 if not smoke else 140,), generator=g).tolist()
    refA, logA = oracle_prefill(model, A)
    refB, logB = oracle_prefill(model, B)

    def pieces_of(ids, cache, first=0, count=None):
        ch = [(s, ids[s:s + 128]) for s in range(0, len(ids), 128)]
        ch = ch[first:first + count] if count else ch[first:]
        return [dict(cache=cache, ids=c, start=s) for s, c in ch]

    res = {}

    def check(label, caches_refs, logits_pairs):
        ok_cache = all(caches_equal(a, b) for a, b in caches_refs)
        ok_log = all(torch.equal(a, b) for a, b in logits_pairs)
        ok_tok = all(int(a.argmax()) == int(b.argmax()) for a, b in logits_pairs)
        res[label] = dict(cache_exact=ok_cache, logits_exact=ok_log, token_same=ok_tok)
        print(f"Part C {label:48s} cache {'EXACT' if ok_cache else 'DIFF'}  logits {'EXACT' if ok_log else 'DIFF'}  "
              f"token {'same' if ok_tok else 'DIFFERENT'}", flush=True)

    cA = DynamicCache(config=model.config)
    out = multi_forward(model, pieces_of(A, cA))
    check("C1 one prompt, all chunks in one pass", [(cA, refA)], [(out[-1], logA)])

    cA, cB = DynamicCache(config=model.config), DynamicCache(config=model.config)
    out = multi_forward(model, pieces_of(A, cA) + pieces_of(B, cB))
    nA = len(pieces_of(A, cA))
    check("C2 two prompts in one pass", [(cA, refA), (cB, refB)], [(out[nA - 1], logA), (out[-1], logB)])

    cA = DynamicCache(config=model.config)
    nch = len(pieces_of(A, cA))
    for f in range(0, nch, 2):
        out = multi_forward(model, pieces_of(A, cA, f, 2))
    check("C3 one prompt, 2 chunks per pass", [(cA, refA)], [(out[-1], logA)])

    cA = DynamicCache(config=model.config)
    out = multi_forward(model, pieces_of(A, cA), slice_norm=False)
    check("C4 = C1 with norms over the whole pass", [(cA, refA)], [(out[-1], logA)])

    cA = DynamicCache(config=model.config)
    out = multi_forward(model, pieces_of(A, cA), slice_linear=True)
    check("C5 = C1 with per-chunk linears (control)", [(cA, refA)], [(out[-1], logA)])
    return res, A


# ------------------------------------------------------------------------------------------------ Part D
def timed(fn, dev, reps=10):
    ts = []
    for _ in range(reps + 2):
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if dev == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts[2:])


def gpu_timed(fn, reps=20):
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
def part_d(model, dev, A, smoke):
    res = {"linear_ms": {}}
    if dev != "cuda":
        return res
    mods = dict(model.named_modules())
    total = {M: 0.0 for M in (128, 256, 384, 512, 768, 1024)}
    for p in PARTS + ("lm_head",):
        nm = p if p == "lm_head" else f"model.layers.0.{p}"
        lin = mods[nm]
        X = torch.randn(1, 1024, lin.weight.shape[1], device=dev, dtype=lin.weight.dtype)
        row = {}
        for M in total:
            row[M] = round(gpu_timed(lambda: F.linear(X[:, :M], lin.weight, lin.bias)), 4)
            if p != "lm_head":
                total[M] += row[M] * model.config.num_hidden_layers
        res["linear_ms"][nm] = row
        print(f"Part D {nm:34s} " + "  ".join(f"M{M}: {t:.3f} ms ({t / (M / 128):.3f}/128 rows)" for M, t in row.items()))
    res["all_layers_linear_ms"] = {M: round(t, 2) for M, t in total.items()}
    print("Part D all 28 layers' linears (no head): " +
          "  ".join(f"M{M}: {t:.1f} ms = {t / (M / 128):.1f} per 128 rows" for M, t in total.items()))

    def oracle():
        oracle_prefill(model, A)

    def one_pass():
        multi_forward(model, [dict(cache=c, ids=A[s:s + 128], start=s)
                              for c in [DynamicCache(config=model.config)] for s in range(0, len(A), 128)])

    def two_per_pass():
        c = DynamicCache(config=model.config)
        ch = [dict(cache=c, ids=A[s:s + 128], start=s) for s in range(0, len(A), 128)]
        for f in range(0, len(ch), 2):
            multi_forward(model, ch[f:f + 2])

    for label, fn in (("oracle chunk loop (eager)", oracle), ("one pass, all chunks (eager)", one_pass),
                      ("two chunks per pass (eager)", two_per_pass)):
        res[label] = round(timed(fn, dev, reps=5), 1)
        print(f"Part D {len(A)}-token prompt, {label:32s} {res[label]:7.1f} ms wall", flush=True)
    try:
        from torch.profiler import ProfilerActivity, profile
        for label, fn in (("oracle", oracle), ("one_pass", one_pass), ("two_per_pass", two_per_pass)):
            fn()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                fn()
                torch.cuda.synchronize()
            busy = sum(e.time_range.end - e.time_range.start for e in prof.events()
                       if str(getattr(e, "device_type", "")).endswith("CUDA")) / 1000
            res[f"gpu_kernel_ms {label}"] = round(busy, 1)
            print(f"Part D GPU kernel time, {label:14s} {busy:7.1f} ms", flush=True)
    except Exception as e:  # noqa: BLE001
        res["profile_error"] = repr(e)[:200]
    return res


# ------------------------------------------------------------------------------------------------ Part E
@torch.inference_mode()
def part_e(model, dev):
    if dev != "cuda":
        return {}
    from torch.profiler import ProfilerActivity, profile
    mods = dict(model.named_modules())
    res = {}
    for p in PARTS + ("lm_head",):
        nm = p if p == "lm_head" else f"model.layers.0.{p}"
        lin = mods[nm]
        for M in (59, 128, 768):
            X = torch.randn(1, M, lin.weight.shape[1], device=dev, dtype=lin.weight.dtype)
            F.linear(X, lin.weight, lin.bias)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                F.linear(X, lin.weight, lin.bias)
                torch.cuda.synchronize()
            res[f"{nm} M{M}"] = sorted({e.name[:100] for e in prof.events()
                                        if str(getattr(e, "device_type", "")).endswith("CUDA")})
    for k, v in res.items():
        print(f"Part E {k:36s} {v}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cpu-smoke", action="store_true")
    args = ap.parse_args()
    if args.out is None:
        args.out = "/tmp/smoke_multichunk_probe.json" if args.cpu_smoke else "results/multichunk_probe.json"
    if args.cpu_smoke:
        from tests.helpers import tiny_qwen
        model, dev = tiny_qwen(torch.float32, vocab=50000), "cpu"
    else:
        assert torch.cuda.is_available(), "run on a Colab T4"
        from bench.run_practice import load_target
        model, _ = load_target("cuda")
        dev = "cuda"
    model.eval()
    nl = model.config.num_hidden_layers
    layers = sorted({0, nl // 2, nl - 1})
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(1, model.config.vocab_size, (768 if not args.cpu_smoke else 384,), generator=g).tolist()
    res = {"gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu (smoke)", "torch": torch.__version__}
    t = time.time()
    res["A_linear_rows"] = part_a(model, dev, ids, layers, args.cpu_smoke)
    res["B_norm"] = part_b(model, dev, ids)
    res["C_forward"], A = part_c(model, dev, args.cpu_smoke)
    res["D_time"] = part_d(model, dev, A, args.cpu_smoke)
    res["E_kernels"] = part_e(model, dev)
    a = res["A_linear_rows"]
    res["verdict"] = dict(
        big_M_rows_exact_all_shapes={M: all(r["big"].get(M, [0])[0] == 0 for r in a.values())
                                     for M in next(iter(a.values()))["big"]},
        partial_inside_big_exact={m: all(r["partial_in_big"][m][0] == 0 for r in a.values())
                                  for m in next(iter(a.values()))["partial_in_big"]},
        whole_forward=res["C_forward"])
    print("\nVERDICT:", json.dumps(res["verdict"], indent=None))
    print(f"({time.time() - t:.0f} s)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
