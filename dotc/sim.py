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
    multi_base: float = 0.0         # multi-chunk prefill (round 12): a pass of P full chunks costs
    multi_per_chunk: float = 0.0    #   multi_base + P * multi_per_chunk; 0 = no multi pass in the simulation
    multi_finals: bool = False      # hold last chunks in the pass too (engine.multi_finals)
    bdecode_base: float = 0.0       # batched decode (round 13): one pass of B >= 2 streams costs
    bdecode_per: float = 0.0        #   bdecode_base + B * bdecode_per + decode_per_ctx * (sum of contexts)
    bdecode_max: int = 8            #   0 = no batched decode in the simulation
    bdecode_table: dict = None      # {B: ms of one pass} measured on the T4 (overrides base + per; contexts added)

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


class _SimCache:
    """Cache handle: the tokens in the cache. Mutable, like transformers' DynamicCache (grows in place)."""

    __slots__ = ("toks",)

    def __init__(self, toks=()):
        self.toks = tuple(toks)


class SimExecutor:
    def __init__(self, clock: VirtualClock, cost: CostModel):
        self.clock = clock
        self.cost = cost
        self.multi_ok = cost.multi_per_chunk > 0
        self.multi_max = 8
        self.multi_finals = bool(cost.multi_finals)
        self.bdecode_ok = cost.bdecode_per > 0 or bool(cost.bdecode_table)
        self.bdecode_max = int(cost.bdecode_max)

    def now(self) -> float:
        return self.clock.now()

    def est_decode_ms(self, ctx: int) -> float:
        return self.cost.decode(ctx)

    def est_chunk_ms(self, n: int, ctx: int, final: bool = True) -> float:
        return self.cost.chunk(n, ctx) - (0.0 if final else self.cost.head_skip_per_tok * n)

    def est_multi_ms(self, P: int) -> float:
        if P <= 0:
            return 0.0
        if P == 1:
            return self.est_chunk_ms(128, 0, final=False)
        return self.cost.multi_base + self.cost.multi_per_chunk * P

    def est_bdecode_ms(self, ctxs) -> float:
        if not ctxs:
            return 0.0
        if len(ctxs) == 1:
            return self.cost.decode(ctxs[0])
        return min(self._pass_ms(ctxs), sum(self.cost.decode(c) for c in ctxs))

    def _pass_ms(self, ctxs):
        B, tab = len(ctxs), self.cost.bdecode_table
        if tab:
            base = tab[min(b for b in tab if b >= B)]
        else:
            base = self.cost.bdecode_base + self.cost.bdecode_per * B
        return base + self.cost.decode_per_ctx * sum(ctxs)

    def decode_multi(self, items):
        if len(items) == 1 or self._pass_ms([len(c.toks) + 1 for c, _ in items]) >= \
                sum(self.cost.decode(len(c.toks) + 1) for c, _ in items):
            return [self.decode(c, t)[1] for c, t in items]
        out = []
        for cache, tok in items:
            cache.toks = cache.toks + (tok,)
            out.append(fake_token(cache.toks))
        self.clock.advance(self._pass_ms([len(c.toks) for c, _ in items]))
        return out

    def new_cache(self):
        return _SimCache()

    @staticmethod
    def _c(cache):
        return cache if isinstance(cache, _SimCache) else _SimCache(cache or ())

    def prefill(self, cache, ids, final: bool = True, cap_hint: int = 0):
        cache = self._c(cache)
        ctx = len(cache.toks)
        cache.toks = cache.toks + tuple(ids)
        self.clock.advance(self.est_chunk_ms(len(ids), ctx, final))
        if not final and self.cost.head_skip_per_tok > 0:
            return cache, SimLazy(fake_token(cache.toks), len(ids))
        return cache, fake_token(cache.toks)

    def prefill_multi(self, items):
        if len(items) == 1:
            cache, ids, final = items[0]
            return [self.prefill(cache, ids, final)[1]]
        out = []
        for cache, ids, final in items:
            cache.toks = cache.toks + tuple(ids)
            t = fake_token(cache.toks)
            out.append(t if final or self.cost.head_skip_per_tok <= 0 else SimLazy(t, len(ids)))
        self.clock.advance(self.est_multi_ms(len(items)))
        return out

    def materialize(self, tok):
        if isinstance(tok, SimLazy):
            self.clock.advance(self.cost.head_skip_per_tok * tok.n)
            return tok.tok
        return tok

    def decode(self, cache, tok):
        cache = self._c(cache)
        cache.toks = cache.toks + (tok,)
        self.clock.advance(self.cost.decode(len(cache.toks)))
        return cache, fake_token(cache.toks)

    def on_step(self):
        self.clock.advance(self.cost.step_overhead)

    def to_host(self, h):
        return h

    def token_handle(self, t):
        return t

    def clone(self, cache, length):
        self.clock.advance(self.cost.clone_ms)
        toks = self._c(cache).toks
        return _SimCache(toks if length is None else toks[:length])


def sim_oracle(prompt, out_n):
    seq = tuple(prompt)
    out = [fake_token(seq)]
    while len(out) < out_n:
        seq = seq + (out[-1],)
        out.append(fake_token(seq))
    return out
