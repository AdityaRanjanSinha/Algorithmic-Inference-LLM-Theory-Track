"""T4 probe: does it matter HOW the judge's oracle computes the first token?

    python tools/probe_oracle_style.py               # ~3 minutes on a T4 (uses public-inputs.json if present)
    python tools/probe_oracle_style.py --cpu-smoke

The brief says the oracle runs each request alone with 128-token chunks and greedy argmax, and commits the
first token "from the final prefill chunk's logits". There are two common ways to get those logits:

  A. model(input_ids=chunk, past_key_values=cache)            -> lm_head on EVERY row of the chunk (the default,
                                                                 logits_to_keep=0). This is what our engine does.
  B. model(..., logits_to_keep=1), which is what transformers' generate() passes (also with prefill_chunk_size)
                                                              -> lm_head on the LAST row only.

The last row's logits are mathematically the same, but the matrix multiply has a different shape (M = n rows vs
M = 1), so the GPU may add in a different order and the bits can differ. Only an exact tie-breaker flip of the
argmax would change a token. Decode steps are not affected (one row either way).

This probe measures, over many prompts, how often A and B give (1) different bits and (2) a different first
token, and checks which of the two generate(prefill_chunk_size=128) agrees with. If (2) is zero, the oracle's
style cannot cost us exactness points; if not, it is worth asking the organisers which call their oracle uses.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def prompts_for(vocab, n, inputs):
    rng = random.Random(0)
    out = []
    streams = []
    if inputs and Path(inputs).exists():
        d = json.loads(Path(inputs).read_text())
        streams = [r["prompt_ids"] for fam in ("burst", "pressure") for r in d[fam]]
        out += [list(s) for s in streams]                       # the public prompts themselves
    while len(out) < n:
        L = rng.choice([rng.randint(1, 768), rng.randint(1, 160), rng.choice([128, 256, 512, 768])])
        if streams and rng.random() < 0.6:                       # real text, cut at a random point
            s = rng.choice(streams)
            k = rng.randrange(len(s))
            out.append((s[k:] + s[:k])[:L] if L <= len(s) else (s * (L // len(s) + 1))[:L])
        else:
            out.append([rng.randrange(1, vocab) for _ in range(L)])
    return out[:n]


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--generate-n", type=int, default=60, help="prompts also checked with generate()")
    ap.add_argument("--inputs", default="public-inputs.json")
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--out", default="results/oracle_style_probe.json")
    a = ap.parse_args()
    if a.cpu_smoke:
        from tests.helpers import tiny_qwen
        model, dev = tiny_qwen(torch.float32), "cpu"
        a.n, a.generate_n = 40, 5
    else:
        from bench.run_practice import load_target
        model, _ = load_target("cuda")
        dev = "cuda"
    vocab = model.config.vocab_size
    if not a.cpu_smoke:
        from bench.prepare_inputs import ensure
        ensure(a.inputs)
    ps = prompts_for(vocab, a.n, a.inputs)
    bit_diff = flips = 0
    margins, flip_cases = [], []
    gen_agree = {"A (all rows)": 0, "B (last row)": 0, "neither": 0}
    for idx, p in enumerate(ps):
        cache, start = None, 0
        while len(p) - start > 128:                           # all but the last chunk
            cache = model(input_ids=torch.tensor([p[start:start + 128]], device=dev), past_key_values=cache,
                          use_cache=True).past_key_values
            start += 128
        last = torch.tensor([p[start:]], device=dev)

        def fresh():      # the forward appends to the cache it is given, so each call gets its own copy
            if cache is None:
                return None
            from transformers import DynamicCache
            return DynamicCache(ddp_cache_data=[(l.keys, l.values) for l in cache.layers])
        A = model(input_ids=last, past_key_values=fresh(), use_cache=True).logits[0, -1]
        B = model(input_ids=last, past_key_values=fresh(), use_cache=True, logits_to_keep=1).logits[0, -1]
        ta, tb = int(A.argmax()), int(B.argmax())
        top2 = torch.topk(A.float(), 2).values
        margins.append(float(top2[0] - top2[1]))
        bit_diff += not torch.equal(A, B)
        if ta != tb:
            flips += 1
            flip_cases.append(dict(prompt_len=len(p), a=ta, b=tb, margin=margins[-1]))
        if idx < a.generate_n:
            from transformers import GenerationConfig
            gc = GenerationConfig(do_sample=False, max_new_tokens=1, prefill_chunk_size=128,
                                  pad_token_id=model.config.eos_token_id or 0)
            ids = torch.tensor([p], device=dev)
            g = int(model.generate(ids, attention_mask=torch.ones_like(ids), generation_config=gc)[0, -1])
            gen_agree["A (all rows)" if g == ta and ta == tb else
                      ("A (all rows)" if g == ta else ("B (last row)" if g == tb else "neither"))] += 1
            if ta != tb:
                print(f"  prompt {idx}: generate() gave {g}, A {ta}, B {tb}")
    res = dict(prompts=len(ps), last_row_bits_differ=bit_diff, first_token_flips=flips,
               near_ties_below_0_0625=sum(m < 0.0625 for m in margins), flip_cases=flip_cases,
               generate_first_token_matches=gen_agree)
    print(json.dumps({k: v for k, v in res.items() if k != "flip_cases"}, indent=1))
    print(f"\n{len(ps)} prompts: the last row's logits differ in the bits for {bit_diff}; the first token differs for "
          f"{flips}." + (" The oracle's style cannot cost exactness on prompts like these."
                         if flips == 0 else " Ask the organisers which call their oracle uses."))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
