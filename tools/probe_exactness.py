"""Large exactness probe (run on the Colab T4): are batched decoding and speculative verification
bitwise-safe for greedy output, at scale?

    python tools/probe_exactness.py --out results/exactness_probe.json          # ~25-35 min on a T4
    python tools/probe_exactness.py --cpu-smoke                                 # plumbing only

Prompts (default 3 x 64 = 192), lengths 16-768:
  * records  - the organisers' text records, shuffled and recombined like the public traces
  * sampled  - natural text sampled from Qwen itself (temperature 1) after a records prompt, so the
               content is varied, fluent English
  * random   - random token ids (a stress test: odd, low-confidence distributions)

Reference = our oracle (each prompt alone, 128-token chunks, single-token greedy decode), with the top-2
logit margin logged at every output position (a small margin = a near tie = where a flip can happen).

Modes (each compared token by token with the reference; prefill is always exact, oracle-style):
  * batch2 / batch4 / batch8 - decode B requests together in one forward (left-padded cache, attention
    mask, per-row positions), as a batching engine would.
  * spec_oracle_k4 - speculative verification with a perfect draft (the reference's own next 4 tokens),
    so every step verifies 5 tokens in one forward: a pure test of the multi-token shape.
  * spec_lookup_k4 - realistic speculative decoding with a prompt-lookup (n-gram) draft; also measures how
    many tokens each forward produces, which decides whether it could pay off.
A prompt "flips" if any output token differs from the reference; the first flip position and the
reference margin there are logged. Timings per forward are logged for the points estimate.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotc.oracle import oracle_tokens  # noqa: E402

CHUNK = 128


def sync(dev):
    if dev.startswith("cuda"):
        torch.cuda.synchronize()


@torch.inference_mode()
def prefill(model, dev, prompt):
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    for s in range(0, len(prompt), CHUNK):
        x = torch.tensor([prompt[s:s + CHUNK]], dtype=torch.long, device=dev)
        out = model(input_ids=x, past_key_values=cache, use_cache=True)
        cache, logits = out.past_key_values, out.logits[:, -1, :]
    return cache, logits


@torch.inference_mode()
def reference(model, dev, prompt, n):
    """Oracle tokens plus the top-2 logit margin at every output position."""
    cache, logits = prefill(model, dev, prompt)
    toks, margins = [], []
    while True:
        top = torch.topk(logits.float(), 2, dim=-1)
        tok = logits.argmax(dim=-1, keepdim=True)
        toks.append(int(tok.item()))
        margins.append(float(top.values[0, 0] - top.values[0, 1]))
        if len(toks) == n:
            return toks, margins
        out = model(input_ids=tok, past_key_values=cache, use_cache=True)
        cache, logits = out.past_key_values, out.logits[:, -1, :]


@torch.inference_mode()
def batched_decode(model, dev, prompts, n, times):
    from transformers import DynamicCache
    caches, first = [], []
    for p in prompts:
        c, lg = prefill(model, dev, p)
        caches.append(c)
        first.append(int(lg.argmax(dim=-1).item()))
    B, L = len(prompts), max(len(p) for p in prompts)
    nl = len(caches[0].layers)
    data = []
    for li in range(nl):
        ks, vs = [], []
        for c, p in zip(caches, prompts):
            k, v = c.layers[li].keys, c.layers[li].values
            pad = L - len(p)
            if pad:
                z = torch.zeros(k.shape[0], k.shape[1], pad, k.shape[3], dtype=k.dtype, device=k.device)
                k, v = torch.cat([z, k], 2), torch.cat([z, v], 2)
            ks.append(k)
            vs.append(v)
        data.append((torch.cat(ks, 0), torch.cat(vs, 0)))
    cache = DynamicCache(ddp_cache_data=data)
    mask = torch.zeros(B, L, dtype=torch.long, device=dev)
    for i, p in enumerate(prompts):
        mask[i, L - len(p):] = 1
    pos = torch.tensor([[len(p)] for p in prompts], device=dev)
    outs = [[t] for t in first]
    tok = torch.tensor([[t] for t in first], device=dev)
    for _ in range(n - 1):
        mask = torch.cat([mask, torch.ones(B, 1, dtype=torch.long, device=dev)], 1)
        sync(dev)
        t0 = time.perf_counter()
        out = model(input_ids=tok, past_key_values=cache, attention_mask=mask, position_ids=pos, use_cache=True)
        tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        sync(dev)
        times.append((time.perf_counter() - t0) * 1000)
        cache = out.past_key_values
        pos = pos + 1
        for i in range(B):
            outs[i].append(int(tok[i, 0].item()))
    return outs


def lookup_draft(ctx, k, max_n=3):
    for n in range(max_n, 0, -1):
        if len(ctx) <= n:
            continue
        tail = ctx[-n:]
        for s in range(len(ctx) - n - 1, -1, -1):
            if ctx[s:s + n] == tail:
                return ctx[s + n:s + n + k]
    return []


@torch.inference_mode()
def speculative(model, dev, prompt, n, k, draft_fn, times):
    cache, lg = prefill(model, dev, prompt)
    outs = [int(lg.argmax(dim=-1).item())]
    forwards = 0
    while len(outs) < n:
        d = draft_fn(prompt, outs)[: max(0, min(k, n - len(outs) - 1))]
        x = torch.tensor([[outs[-1]] + d], device=dev)
        base = cache.get_seq_length()
        sync(dev)
        t0 = time.perf_counter()
        out = model(input_ids=x, past_key_values=cache, use_cache=True)
        pred = out.logits[0].argmax(dim=-1).tolist()
        sync(dev)
        times.append(((len(d) + 1), (time.perf_counter() - t0) * 1000))
        forwards += 1
        cache = out.past_key_values
        acc = 0
        while acc < len(d) and d[acc] == pred[acc]:
            acc += 1
        outs.extend(pred[:acc + 1])
        cache.crop(base + acc + 1)
    return outs[:n], forwards


def make_prompts(per_group, rng, tok, model, dev, vocab, max_len):
    lens = lambda: rng.choice([rng.randint(16, max_len), rng.randint(16, 200), rng.choice([128, 256, 512, max_len])])
    groups = {"records": [], "sampled": [], "random": []}
    if tok is not None:
        man = json.loads((ROOT / "bench" / "public-workloads.json").read_text())
        recs = man["records"]

        def rec_text():
            r = recs[:]
            rng.shuffle(r)
            r = r[: rng.randint(2, len(r))]
            return man["common"] + "\n".join(r * 8) + "\nNext entry:"
        for _ in range(per_group):
            ids = tok.encode(rec_text(), add_special_tokens=False)
            groups["records"].append(ids[: lens()])
        seeds = [tok.encode(rec_text(), add_special_tokens=False)[:64] for _ in range(per_group)]
        torch.manual_seed(rng.randint(0, 10 ** 6))
        for s0 in range(0, per_group, 16):
            batch = seeds[s0:s0 + 16]
            x = torch.tensor(batch, device=dev)
            with torch.inference_mode():
                g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True, temperature=1.0,
                                   top_k=0, top_p=1.0, max_new_tokens=max_len, min_new_tokens=max_len,
                                   pad_token_id=tok.eos_token_id)
            for row in g.tolist():
                groups["sampled"].append(row[64:][: lens()])
    else:   # CPU smoke: no tokenizer
        for gname in ("records", "sampled"):
            groups[gname] = [[rng.randrange(1, vocab) for _ in range(lens())] for _ in range(per_group)]
    groups["random"] = [[rng.randrange(1, vocab) for _ in range(lens())] for _ in range(per_group)]
    return [(g, p) for g, ps in groups.items() for p in ps]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/exactness_probe.json")
    ap.add_argument("--per-group", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu-smoke", action="store_true")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    if args.cpu_smoke:
        from tests.helpers import tiny_qwen
        model, dev, tok, vocab, max_len = tiny_qwen(torch.float32, vocab=512), "cpu", None, 512, 300
        args.per_group, args.new_tokens = min(args.per_group, 4), min(args.new_tokens, 12)
    else:
        assert torch.cuda.is_available(), "run on a Colab T4"
        from transformers import AutoTokenizer
        from bench.run_practice import TARGET, TARGET_REVISION, load_target
        dev, vocab, max_len = "cuda", 150000, 768
        model, _ = load_target(dev)
        tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)

    t = time.time()
    prompts = make_prompts(args.per_group, rng, tok, model, dev, vocab, max_len)
    print(f"{len(prompts)} prompts built in {time.time() - t:.0f}s", flush=True)

    t = time.time()
    ref = [reference(model, dev, p, args.new_tokens) for _, p in prompts]
    for i in range(3):     # our margin-logging reference must equal the project's oracle
        assert ref[i][0] == oracle_tokens(model, dev, prompts[i][1], args.new_tokens), "reference != oracle"
    margins = [m for _, ms in ref for m in ms]
    print(f"reference done in {time.time() - t:.0f}s; output positions {len(margins)}, "
          f"near ties: margin<0.05: {sum(m < 0.05 for m in margins)}, <0.25: {sum(m < 0.25 for m in margins)}, "
          f"exact ties (0): {sum(m == 0 for m in margins)}", flush=True)

    res = dict(environment=dict(gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu (smoke)",
                                torch=torch.__version__, transformers=__import__("transformers").__version__),
               settings=vars(args), n_prompts=len(prompts),
               prompt_lengths=[len(p) for _, p in prompts], groups=[g for g, _ in prompts],
               margin_hist={f"<{x}": sum(m < x for m in margins) for x in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)},
               positions=len(margins), modes={})

    def record(mode, outs, extra=None):
        flips = []
        for i, o in enumerate(outs):
            want, ms = ref[i]
            if o != want:
                j = next(j for j, (a, b) in enumerate(zip(o, want)) if a != b)
                flips.append(dict(prompt=i, group=prompts[i][0], prompt_len=len(prompts[i][1]), position=j,
                                  ref_margin=round(ms[j], 4), got=o[j], want=want[j]))
        by = {g: sum(f["group"] == g for f in flips) for g in ("records", "sampled", "random")}
        res["modes"][mode] = dict(flipped_prompts=len(flips), of=len(outs), by_group=by, flips=flips, **(extra or {}))
        print(f"{mode:16s} flipped prompts {len(flips):3d} / {len(outs)}  by group {by}  "
              + (" ".join(f"{k} {v}" for k, v in (extra or {}).items() if not isinstance(v, (list, dict)))),
              flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1))

    # single-request decode timing (the engine's normal shape), for the comparison
    single = []
    c, lg = prefill(model, dev, prompts[0][1])
    x = lg.argmax(dim=-1, keepdim=True)
    with torch.inference_mode():
        for _ in range(20):
            sync(dev)
            t0 = time.perf_counter()
            out = model(input_ids=x, past_key_values=c, use_cache=True)
            sync(dev)
            single.append((time.perf_counter() - t0) * 1000)
            c, x = out.past_key_values, out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    res["single_decode_ms_median"] = statistics.median(single[5:])

    order = list(range(len(prompts)))
    random.Random(args.seed + 1).shuffle(order)       # mix groups and lengths inside each batch
    for B in (2, 4, 8):
        t, times, outs = time.time(), [], [None] * len(prompts)
        with torch.inference_mode():
            for s in range(0, len(order), B):
                idx = order[s:s + B]
                for i, o in zip(idx, batched_decode(model, dev, [prompts[i][1] for i in idx], args.new_tokens, times)):
                    outs[i] = o
        record(f"batch{B}", outs, dict(step_ms_median=round(statistics.median(times), 2), seconds=round(time.time() - t)))

    for name, fn in (("spec_oracle_k%d" % args.k, None), ("spec_lookup_k%d" % args.k, None)):
        t, times, outs, fw = time.time(), [], [], 0
        for i, (_, p) in enumerate(prompts):
            if name.startswith("spec_oracle"):
                want = ref[i][0]
                draft = lambda prompt, o, want=want: want[len(o):len(o) + args.k]
            else:
                draft = lambda prompt, o: lookup_draft(prompt + o, args.k)
            o, f = speculative(model, dev, p, args.new_tokens, args.k, draft, times)
            outs.append(o)
            fw += f
        per_len = {}
        for n_tok, ms in times:
            per_len.setdefault(n_tok, []).append(ms)
        record(name, outs, dict(tokens_per_forward=round((len(prompts) * args.new_tokens - len(prompts)) / max(1, fw), 3),
                                forward_ms_median_by_tokens={k: round(statistics.median(v), 2) for k, v in sorted(per_len.items())},
                                seconds=round(time.time() - t)))

    total = sum(m["flipped_prompts"] for m in res["modes"].values())
    print(f"\nsingle decode {res['single_decode_ms_median']:.2f} ms; total flipped prompts over all modes: {total}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
