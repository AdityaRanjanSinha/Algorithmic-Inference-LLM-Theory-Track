"""Reference outputs: each request run alone, 128-token prefill chunks, then single-token greedy decode.
This is our reading of the judge's oracle ("runs each request alone with the same chunk size and greedy
argmax"). Written independently of the engine's executor on purpose, so the tests compare two separate
implementations.
"""
from __future__ import annotations

import torch


@torch.inference_mode()
def oracle_tokens(model, device, prompt_ids, out_n, chunk=128):
    cache = None
    logits = None
    for s in range(0, len(prompt_ids), chunk):
        x = torch.tensor([prompt_ids[s:s + chunk]], dtype=torch.long, device=device)
        out = model(input_ids=x, past_key_values=cache, use_cache=True)
        cache, logits = out.past_key_values, out.logits[:, -1, :]
    tok = logits.argmax(dim=-1, keepdim=True)
    toks = [int(tok.item())]
    while len(toks) < out_n:            # EOS is an ordinary token: always produce out_n tokens
        out = model(input_ids=tok, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        toks.append(int(tok.item()))
    return toks


def oracle_for_fixture(model, device, fixture, chunk=128):
    return {r["request_id"]: oracle_tokens(model, device, r["prompt_ids"], r["output_tokens"], chunk)
            for r in fixture}
