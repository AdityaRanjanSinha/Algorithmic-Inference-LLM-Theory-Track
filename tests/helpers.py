import random
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM


def tiny_qwen(dtype=torch.float32, seed=0, init_range=0.2, vocab=512, hidden=128, layers=2, heads=4, kv=2, inter=256):
    """Randomly initialised Qwen2 with grouped-query attention, like Qwen2.5 but tiny."""
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                      num_attention_heads=heads, num_key_value_heads=kv, max_position_embeddings=4096,
                      use_sliding_window=False, tie_word_embeddings=True,
                      initializer_range=init_range)
    cfg._attn_implementation = "sdpa"
    m = Qwen2ForCausalLM(cfg).to(dtype).eval()
    return m


def context(model, device="cpu"):
    return SimpleNamespace(target=model, device=device, eos_id=0, max_active=8)


def random_fixture(seed, vocab=512, n=12, max_prompt=300, max_out=12, spread_ms=150, pressure=False):
    rng = random.Random(seed)
    pool, reqs = [], []
    for i in range(n):
        k = rng.random()
        L = rng.choice([1, 5, 127, 128, 129, 200, 256, rng.randint(1, max_prompt)])
        if pool and k < 0.2:
            p = list(rng.choice(pool))                                   # exact repeat
        elif pool and k < 0.45:
            base = rng.choice(pool)                                      # shared prefix
            cut = rng.choice([min(len(base), 128), rng.randint(1, len(base))])
            p = base[:cut] + [rng.randrange(vocab) for _ in range(max(0, L - cut))]
        else:
            p = [rng.randrange(vocab) for _ in range(L)]
        pool.append(p)
        steady = pressure and i < 4
        reqs.append(dict(request_id=f"q{i}", arrival_ms=0 if steady else rng.randint(0, spread_ms),
                         prompt_ids=p, output_tokens=rng.randint(12, max_out + 12) if steady else rng.randint(1, max_out),
                         steady=steady))
    if not pressure:
        reqs.sort(key=lambda r: r["arrival_ms"])
    return reqs
