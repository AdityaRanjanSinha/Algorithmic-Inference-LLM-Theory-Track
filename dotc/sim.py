"""A simulated executor: same interface as the real one, but it charges a cost model on a
virtual clock and produces deterministic fake tokens. Used to compare scheduling policies
quickly on CPU, on the public traces and on many random traces inside the official envelope.

Fake token rule: the next token is a hash of the full token sequence so far, so the "oracle"
for a request is well defined and identical prompts give identical outputs, exactly like greedy
decoding with a real model.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CostModel:
    """Milliseconds for one forward pass. Defaults are a guess for HF eager Qwen2.5-1.5B on a T4;
    calibrate them from bench/calibrate.py output on Colab."""
    decode_base: float = 25.0       # one single-token decode, mostly CPU launch overhead + weight reads
    decode_per_ctx: float = 0.004   # extra per cached token (attention reads the cache)
    chunk_base: float = 18.0        # fixed part of a prefill chunk
    chunk_per_tok: float = 0.21     # per prompt token in the chunk (compute bound)
    chunk_per_tok_ctx: float = 0.00004  # attention to earlier chunks
    clone_ms: float = 0.3           # copying a cached prefix
    step_overhead: float = 0.2      # driver + Python per step
    head_skip_per_tok: float = 0.0  # saved per token when a non-final chunk skips the output head (0 = never)

    def decode(self, ctx: int) -> float:
        return self.decode_base + self.decode_per_ctx * ctx

    def chunk(self, n: int, ctx: int) -> float:
        return self.chunk_base + self.chunk_per_tok * n + self.chunk_per_tok_ctx * n * ctx


class VirtualClock:
    def __init__(self):
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def advance(self, ms: float) -> None:
        self.t += ms

    def sleep_until(self, t: float) -> None:
        self.t = max(self.t, t)


class SimLazy:
    def __init__(self, tok, n):
        self.tok, self.n = tok, n


def fake_token(seq: tuple) -> int:
    return hash(seq) % 50000


class SimExecutor:
    """Cache handle = tuple of all tokens in the cache."""

    def __init__(self, clock: VirtualClock, cost: CostModel):
        self.clock = clock
        self.cost = cost

    def now(self) -> float:
        return self.clock.now()

    def est_decode_ms(self, ctx: int) -> float:
        return self.cost.decode(ctx)

    def est_chunk_ms(self, n: int, ctx: int, final: bool = True) -> float:
        return self.cost.chunk(n, ctx) - (0.0 if final else self.cost.head_skip_per_tok * n)

    def prefill(self, cache, ids, final: bool = True):
        cache = (cache or ()) + tuple(ids)
        self.clock.advance(self.est_chunk_ms(len(ids), len(cache) - len(ids), final))
        if not final and self.cost.head_skip_per_tok > 0:
            return cache, SimLazy(fake_token(cache), len(ids))
        return cache, fake_token(cache)

    def materialize(self, tok):
        if isinstance(tok, SimLazy):
            self.clock.advance(self.cost.head_skip_per_tok * tok.n)
            return tok.tok
        return tok

    def decode(self, cache, tok):
        cache = cache + (tok,)
        self.clock.advance(self.cost.decode(len(cache)))
        return cache, fake_token(cache)

    def on_step(self):
        self.clock.advance(self.cost.step_overhead)

    def to_host(self, h):
        return h

    def token_handle(self, t):
        return t

    def clone(self, cache, length):
        self.clock.advance(self.cost.clone_ms)
        return cache if length is None else cache[:length]


def sim_oracle(prompt, out_n):
    seq = tuple(prompt)
    out = [fake_token(seq)]
    while len(out) < out_n:
        seq = seq + (out[-1],)
        out.append(fake_token(seq))
    return out
