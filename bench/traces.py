"""Workloads: the public practice pair, and random traces inside the official envelope."""
from __future__ import annotations

import json
import random
from pathlib import Path


def load_public(path):
    data = json.loads(Path(path).read_text())
    return data["burst"], data["pressure"]


def synthetic_public(seed=0, vocab=50000):
    """Public trace shapes with fake token ids that keep the same prefix structure as the real ones
    (same topic => same cyclic token stream, so shorter prompts are prefixes of longer ones).
    Used when the real tokenizer is not available (e.g. offline CPU tests)."""
    man = json.loads((Path(__file__).parent / "public-workloads.json").read_text())
    rng = random.Random(seed)
    base = [rng.randrange(1, vocab) for _ in range(200)]
    topics = [base[i * 25:] + base[:i * 25] for i in range(8)]   # rotations, like the kit's converter
    out = {}
    for fam in ("burst", "pressure"):
        out[fam] = []
        for row in man[fam]:
            ids = topics[row["topic"]]
            n = row["prompt_tokens"]
            out[fam].append(dict(request_id=row["request_id"], arrival_ms=row["arrival_ms"],
                                 prompt_ids=(ids * (n // len(ids) + 1))[:n],
                                 output_tokens=row["output_tokens"], steady=row.get("steady", False)))
    return out["burst"], out["pressure"]


def _prompt(rng, pool, vocab, max_len=768):
    n = rng.choice([rng.randint(1, max_len), rng.randint(1, 160), rng.choice([128, 256, 512, 768])])
    kind = rng.random()
    if pool and kind < 0.15:                      # exact repeat
        return list(rng.choice(pool))
    if pool and kind < 0.35:                      # shared prefix, then new tokens
        p = rng.choice(pool)
        k = rng.randint(1, len(p))
        return (p[:k] + [rng.randrange(1, vocab) for _ in range(n)])[:max(n, 1)] if n > k else p[:n]
    return [rng.randrange(1, vocab) for _ in range(n)]


def random_burst(seed, vocab=50000):
    rng = random.Random(seed)
    n = rng.randint(1, 24)
    pool, reqs = [], []
    spread = rng.choice([0, 300, 1000, 5000])
    for i in range(n):
        p = _prompt(rng, pool, vocab)
        pool.append(p)
        reqs.append(dict(request_id=f"r{i}", arrival_ms=rng.randint(0, spread), prompt_ids=p,
                         output_tokens=rng.randint(1, 64)))
    reqs.sort(key=lambda r: r["arrival_ms"])
    return reqs


def random_pressure(seed, vocab=50000):
    rng = random.Random(10_000 + seed)
    pool, reqs = [], []
    plen = rng.choice([16, 64, 128, 128, 200, 512, 768])
    for i in range(4):
        p = _prompt(rng, pool, vocab, max_len=plen) if rng.random() < 0.5 else \
            [rng.randrange(1, vocab) for _ in range(plen)]
        pool.append(p)
        reqs.append(dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=p,
                         output_tokens=rng.randint(12, 64), steady=True))
    m = rng.randint(1, 20)
    offs = sorted([0] + [rng.randint(0, rng.choice([200, 1000, 5000])) for _ in range(m - 1)])
    for i, o in enumerate(offs):
        n = rng.choice([768, rng.randint(256, 768), rng.randint(1, 768)])
        p = _prompt(rng, pool, vocab)
        p = (p * (n // max(1, len(p)) + 1))[:n]
        pool.append(p)
        reqs.append(dict(request_id=f"d{i}", arrival_ms=o, prompt_ids=p,
                         output_tokens=rng.randint(1, 64), steady=False))
    return reqs
