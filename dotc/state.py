"""Per-request bookkeeping shared by the real engine and the simulator.

A request moves through three phases:
  waiting  -> not yet admitted (more than 8 requests are in the system)
  prefill  -> admitted, prompt not fully in the KV cache, no token emitted yet
  decode   -> first token emitted, more tokens still owed
  done     -> all `out_n` tokens emitted
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

CHUNK = 128  # prefill chunk size. Fixed: the oracle uses 128, so any other size changes the arithmetic.


@dataclass(eq=False)
class Req:
    rid: str
    arrival_ms: float
    prompt: list
    out_n: int
    seq: int                      # order in which the engine received it (fixture order for ties)
    admit_seq: int = -1           # order of admission into the active set
    pos: int = 0                  # how many prompt tokens are already in this request's KV cache
    tokens: list = field(default_factory=list)   # committed output tokens
    cache: Any = None             # executor-owned KV cache handle
    next_input: Any = None        # token to feed at the next decode (device tensor in the real engine)
    leader: Optional["Req"] = None  # identical-prompt request whose output we copy (see engine)
    last_commit_ms: Optional[float] = None
    first_commit_ms: Optional[float] = None
    # counters for the report
    reused_prompt_tokens: int = 0
    copied_tokens: int = 0
    computed_chunks: int = 0
    computed_decodes: int = 0

    @property
    def prefilling(self) -> bool:
        return not self.tokens

    @property
    def decoding(self) -> bool:
        return 0 < len(self.tokens) < self.out_n

    @property
    def done(self) -> bool:
        return len(self.tokens) >= self.out_n

    @property
    def remaining(self) -> int:
        return self.out_n - len(self.tokens)

    @property
    def chunks_left(self) -> int:
        left = len(self.prompt) - self.pos
        return (left + CHUNK - 1) // CHUNK
