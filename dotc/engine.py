"""The engine: owns request state, asks a policy what to do, and runs it on an executor.

Separation of concerns (this is what makes the design testable without a GPU):
  * policy.py   decides WHAT to run next (which request gets a decode or a prefill chunk).
  * engine.py   (this file) keeps the books: admission, the 8-commits-per-step rule,
                prefix reuse, copying output for identical prompts, and calling emit().
  * executor    actually runs the model. RealExecutor (model_ops.py) uses the Qwen target on the GPU;
                SimExecutor (sim.py) charges a cost model on a virtual clock.

Exactness argument (why outputs equal the oracle's): every model call the engine makes is
one request, one 128-token-aligned prefill chunk or one single-token decode, on a cache that holds
exactly the tokens the oracle's cache would hold. Prefix reuse only copies KV values that were
produced by the very same sequence of calls, so it changes WHEN work happens, not the arithmetic.
"""
from __future__ import annotations

from collections import defaultdict

from .state import CHUNK, Req

MAX_COMMITS_PER_STEP = 8


class Engine:
    def __init__(self, executor, policy, max_active: int = 8, reuse: bool = True, trace: bool = False):
        self.ex = executor
        self.policy = policy
        self.max_active = max_active
        self.reuse = reuse                    # prefix / identical-prompt reuse on or off
        self.waiting: list[Req] = []
        self.active: list[Req] = []
        self._seq = 0
        self._admitted = 0
        # prefix store: tuple(prompt[:b]) -> (owner request, device handle of argmax at position b-1)
        self._prefix: dict[tuple, tuple[Req, object]] = {}
        self._version = 0                     # bumps when the prefix store changes (invalidates lookups)
        self._step_commits: dict[Req, int] = defaultdict(int)
        self._emit = None
        # pipelined commits: tokens whose forward is queued on the GPU but not yet read back (see _issue)
        self.pipeline = bool(getattr(executor, "pipeline", False))
        self._pending = []
        self.step_no = 0
        self.trace_on = trace
        self.trace: list[dict] = []           # timestamped decisions, for the report and live check
        self.counters = defaultdict(int)
        self._why = ""

    # ------------------------------------------------------------------ driver entry point
    def step(self, arrivals, emit) -> None:
        for a in arrivals:
            self.waiting.append(Req(rid=str(a["request_id"]), arrival_ms=float(a["arrival_ms"]),
                                    prompt=list(a["prompt_ids"]), out_n=int(a["output_tokens"]),
                                    seq=self._seq))
            self._seq += 1
        self._emit = emit
        self._step_commits.clear()
        if hasattr(self.ex, "on_step"):
            self.ex.on_step()
        self.step_start_ms = self.ex.now()
        self.admit()
        for kind, r, why in self.policy.plan(self):
            self._why = why
            if kind == "prefill":
                self._prefill(r)
            elif kind == "decode":
                self._decode(r)
            else:
                raise ValueError(kind)
            if self.policy.admit_mid_step:
                self.admit()
        self._drain(0)                         # every token issued in this step is emitted in this step
        self._prune()
        self.step_no += 1
        self.counters["steps"] += 1

    # ------------------------------------------------------------------ helpers used by policies
    def _prune(self) -> None:
        """Drop finished requests from the active set and free their decode-attention shadows."""
        release = getattr(self.ex, "release", None)
        keep = []
        for r in self.active:
            if r.done:
                if release is not None:
                    release(r.cache)
            else:
                keep.append(r)
        self.active = keep

    def admit(self) -> None:
        self._prune()
        while self.waiting and len(self.active) < self.max_active:
            r = self.waiting.pop(0)            # FIFO admission, same as the baseline
            r.admit_seq = self._admitted
            self._admitted += 1
            self.active.append(r)
            self._log("admit", r)

    def can_commit(self, r: Req) -> bool:
        return self._step_commits[r] < MAX_COMMITS_PER_STEP and not r.done

    def elapsed_in_step(self) -> float:
        return self.ex.now() - self.step_start_ms

    def is_free(self, kind: str, r: Req) -> bool:
        """True if running this action costs (almost) no GPU time because of reuse."""
        if not self.reuse:
            return False
        if r.leader is not None:
            # copying the leader's token, or waiting for it, costs nothing
            return len(r.tokens) < len(r.leader.tokens) or not r.leader.done
        if kind == "prefill":
            if r.pos == 0 and self._identical_leader(r) is not None:
                return True
            return self._lookup(r)[0] > r.pos
        return False

    def est_cost(self, kind: str, r: Req) -> float:
        if self.is_free(kind, r):
            return 0.0
        if kind == "decode":
            return self.ex.est_decode_ms(len(r.prompt) + len(r.tokens))
        n = min(CHUNK, len(r.prompt) - r.pos)
        return self.ex.est_chunk_ms(n, r.pos, final=r.pos + n == len(r.prompt))

    # ------------------------------------------------------------------ actions
    def _commit(self, r: Req, tok: int) -> None:
        assert self.can_commit(r), "policy asked for a 9th commit in one step"
        r.tokens.append(int(tok))
        self._step_commits[r] += 1
        self._emit(r.rid, int(tok))
        r.last_commit_ms = self.ex.now()
        self._log("commit", r, n=len(r.tokens), why=self._why)
        if r.first_commit_ms is None:
            r.first_commit_ms = r.last_commit_ms

    def _issue(self, r: Req, tok_h) -> None:
        """Commit the token a forward just produced. Synchronous mode: read it now. Pipelined mode: reserve the
        token's place (r.tokens gets None, so the policy sees it as produced) and start an async copy; it is
        emitted after the NEXT forward has been queued, so the CPU work of that forward overlaps this one's GPU
        work. Tokens are emitted in the order they were computed, and always within the same step."""
        if not self.pipeline:
            self._commit(r, self.ex.to_host(tok_h))
            return
        assert self.can_commit(r), "policy asked for a 9th commit in one step"
        r.tokens.append(None)
        self._step_commits[r] += 1
        if r.first_commit_ms is None:            # provisional until emitted, so the policy's clocks have a value
            r.first_commit_ms = r.last_commit_ms = self.ex.now()
            r.__dict__["_provisional"] = True
        self._pending.append((r, len(r.tokens) - 1, self.ex.issue_token(tok_h), self._why))
        self._drain(1)

    def _drain(self, keep: int) -> None:
        while len(self._pending) > keep:
            r, i, h, why = self._pending.pop(0)
            tok = self.ex.resolve(h)
            r.tokens[i] = tok
            self._emit(r.rid, int(tok))
            r.last_commit_ms = self.ex.now()
            if self.trace_on:
                self.trace.append(dict(t_ms=round(self.ex.now(), 3), step=self.step_no, ev="commit", rid=r.rid,
                                       n=i + 1, why=why))
            if r.__dict__.pop("_provisional", False):
                r.first_commit_ms = r.last_commit_ms

    def _resolved(self, L: Req, i: int):
        if L.tokens[i] is None:
            self._drain(0)
        return L.tokens[i]

    def _prefill(self, r: Req) -> None:
        if not r.prefilling or not self.can_commit(r):
            return
        if self.reuse and self._follow_or_jump(r):
            return
        n = min(CHUNK, len(r.prompt) - r.pos)
        final = r.pos + n == len(r.prompt)     # only the last chunk's token is committed now
        r.cache, tok_h = self.ex.prefill(r.cache, r.prompt[r.pos:r.pos + n], final=final)
        r.pos += n
        r.computed_chunks += 1
        self.counters["chunks"] += 1
        if self.reuse:
            if self._prefix.setdefault(self._key(r, r.pos), (r, tok_h))[0] is r:
                self._version += 1
        self._log("chunk", r, n=n)
        if r.pos == len(r.prompt):
            r.next_input = tok_h
            self._issue(r, tok_h)

    def _decode(self, r: Req) -> None:
        if not r.decoding or not self.can_commit(r):
            return
        if r.leader is not None:
            L = r.leader
            i = len(r.tokens)
            if i < len(L.tokens):              # identical prompt: the leader already computed this token
                r.copied_tokens += 1
                self.counters["copied_tokens"] += 1
                self._commit(r, self._resolved(L, i))
                return
            if not L.done:                     # leader is still producing; wait for it (costs nothing)
                return
            # Leader finished and we need more tokens: continue from the leader's final cache.
            self._resolved(L, len(L.tokens) - 1)
            r.cache = self.ex.clone(L.cache, None)
            r.next_input = self.ex.token_handle(L.tokens[-1])
            r.leader = None
            self._log("adopt", r)
        r.cache, tok_h = self.ex.decode(r.cache, r.next_input)
        r.next_input = tok_h
        r.computed_decodes += 1
        self.counters["decodes"] += 1
        self._issue(r, tok_h)

    # ------------------------------------------------------------------ reuse
    def _key(self, r: Req, b: int):
        """Dictionary key for the first b prompt tokens of r (hash computed once per request and boundary)."""
        keys = r.__dict__.setdefault("_keys", {})
        k = keys.get(b)
        if k is None:
            k = keys[b] = (b, hash(tuple(r.prompt[:b])))
        return k

    def _lookup(self, r: Req):
        """Longest stored state usable by r: its full prompt, or a 128-aligned prefix of it.
        Cached per request until the store changes or r advances."""
        cached = r.__dict__.get("_lk")
        if cached is not None and cached[0] == self._version and cached[1] == r.pos:
            return cached[2]
        L = len(r.prompt)
        res = (0, None)
        for b in [L] + [b for b in range((L // CHUNK) * CHUNK, 0, -CHUNK) if b != L]:
            if b <= r.pos:
                break
            hit = self._prefix.get(self._key(r, b))
            if hit is not None and hit[0].prompt[:b] == r.prompt[:b]:   # guard against hash collisions
                res = (b, hit)
                break
        r.__dict__["_lk"] = (self._version, r.pos, res)
        return res

    def _identical_leader(self, r: Req):
        for o in self.active:
            if o is not r and o.seq < r.seq and o.leader is None and len(o.prompt) == len(r.prompt) \
                    and o.prompt == r.prompt:
                return o
        return None

    def _follow_or_jump(self, r: Req) -> bool:
        """Returns True if r's prefill action was fully handled by reuse."""
        # 1) Identical prompt already admitted ahead of us: copy its output instead of computing.
        if r.leader is None and r.pos == 0:
            lead = self._identical_leader(r)
            if lead is None:
                b, hit = self._lookup(r)
                if hit is not None and b == len(r.prompt) and hit[0].prompt == r.prompt:
                    lead = hit[0]
            if lead is not None:
                r.leader = lead
                self._log("follow", r, leader=lead.rid)
        if r.leader is not None:
            if r.leader.tokens:
                r.copied_tokens += 1
                r.reused_prompt_tokens = len(r.prompt)
                self.counters["copied_tokens"] += 1
                self._commit(r, self._resolved(r.leader, 0))
            return True                        # either committed, or waiting for the leader's prefill
        # 2) Shared 128-aligned prefix (or same full prompt): copy the KV instead of recomputing it.
        b, hit = self._lookup(r)
        if hit is None:
            return False
        owner, tok_h = hit
        r.cache = self.ex.clone(owner.cache, b)
        r.reused_prompt_tokens += b - r.pos
        self.counters["reused_prompt_tokens"] += b - r.pos
        self._log("prefix_hit", r, owner=owner.rid, tokens=b - r.pos)
        r.pos = b
        if b == len(r.prompt):
            if hasattr(self.ex, "materialize"):    # stored chunk skipped its output head: compute it now
                tok_h = self.ex.materialize(tok_h)
                self._prefix[self._key(r, b)] = (owner, tok_h)
                self.counters["materialized_tokens"] += tok_h is not hit[1]
            r.next_input = tok_h
            self._issue(r, tok_h)
        return True

    # ------------------------------------------------------------------ trace
    def _log(self, ev: str, r: Req, **kw) -> None:
        if self.trace_on:
            self.trace.append(dict(t_ms=round(self.ex.now(), 3), step=self.step_no, ev=ev, rid=r.rid, **kw))
