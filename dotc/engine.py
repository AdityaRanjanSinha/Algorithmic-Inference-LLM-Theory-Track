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

Multi-chunk passes (round 12, only if the executor's build-time check passed): full 128-token chunks the
policy runs back to back are collected and run as one forward pass (dotc/multi.py), in which the linear layers
process all chunks' rows in one call while norms and attention stay per chunk with the oracle's shapes. On the
T4 a matrix product's rows do not depend on the number of rows (checked per shape and on whole forwards), so
each chunk gets the oracle's bits. The collected chunks run before anything that needs them: a prompt's last
chunk, any decode, any reuse of a cache, and the end of the step.

Batched decodes (round 13, only if the executor has a checked batched decode, dotc/bdecode.py): the decodes the
policy asks for back to back (one per stream) are collected and run as ONE pass in which each weight matrix is
read once for all streams, while every row keeps the bits of its own single-stream decode. The collected decodes
run before any prompt chunk, before a second decode of the same stream, before anything reads a collected
token, and at the end of the step. A collected decode's token is emitted when its pass has run (nothing ready is
held back: the token does not exist before that).
"""
from __future__ import annotations

import weakref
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
        if hasattr(executor, "on_idle"):
            executor.on_idle()                 # until the first release the driver may wait too (keep-warm)
            weakref.finalize(self, executor.on_step)       # an engine that is dropped stops its kernel
        # multi-chunk prefill (round 12): full 128-token chunks are collected here instead of run one by one,
        # and run as ONE forward pass when something needs their result (see _flush). Only if the executor has a
        # checked multi-chunk forward (dotc/multi.py); the simulator can model one too.
        self.multi = bool(getattr(executor, "multi_ok", False))
        self.multi_max = int(getattr(executor, "multi_max", 8))
        # hold a prompt's LAST chunk in the pass too (its first token then comes when the pass runs, together
        # with the other chunks collected in this step), instead of running the pass at once
        self.multi_finals = bool(getattr(executor, "multi_finals", False))
        self._batch: list = []                # [(req, ids, final, why)]
        self.pending_ms = 0.0                 # estimated GPU time of the collected chunks
        # batched decode (round 13): decodes of different streams collected and run as one pass (_flush_decodes)
        self.bdec = bool(getattr(executor, "bdecode_ok", False)) and not self.pipeline
        self.bdec_max = int(getattr(executor, "bdecode_max", 8))
        self._dbatch: list = []               # [(req, index of its placeholder in req.tokens, why)]
        self._dset: set = set()
        self.dpending_ms = 0.0                # estimated GPU time of the collected decodes
        self._late_release: list = []         # finished requests whose last decode is still collected

    def now(self) -> float:
        """The executor's clock plus the estimated time of collected-but-not-yet-run chunks, so the policy's
        budget checks see that work as already spent."""
        return self.ex.now() + self.pending_ms + self.dpending_ms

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
        self._flush()
        self._flush_decodes()
        self._drain(0)                         # every token issued in this step is emitted in this step
        self._prune()
        self.step_no += 1
        self.counters["steps"] += 1
        if not self.active and not self.waiting and hasattr(self.ex, "on_idle"):
            self.ex.on_idle()                  # the driver now waits for the next release (keep-warm)
            self.counters["idle_waits"] += 1

    # ------------------------------------------------------------------ helpers used by policies
    def _prune(self) -> None:
        """Drop finished requests from the active set and free their decode-attention shadows."""
        release = getattr(self.ex, "release", None)
        keep = []
        for r in self.active:
            if r.done:
                if r in self._dset:                # its last decode is collected, not run yet
                    self._late_release.append(r)
                elif release is not None:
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
            if self.bdec and r not in self._dset and len(self._dbatch) < self.bdec_max:
                ctxs = [self._ctx(b[0]) for b in self._dbatch]   # marginal cost of one more row in the pass
                return self.ex.est_bdecode_ms(ctxs + [self._ctx(r)]) - self.ex.est_bdecode_ms(ctxs)
            return self.ex.est_decode_ms(self._ctx(r))
        n = min(CHUNK, len(r.prompt) - r.pos)
        if self.multi and n == CHUNK:          # marginal cost of one more chunk in the multi pass
            P = len(self._batch)
            return self.ex.est_multi_ms(P + 1) - self.ex.est_multi_ms(P)
        return self.ex.est_chunk_ms(n, r.pos, final=r.pos + n == len(r.prompt))

    def _ctx(self, r: Req) -> int:
        return len(r.prompt) + len(r.tokens)

    def est_round_ms(self, rs) -> float:
        """GPU time of one decode for every request in rs: one batched pass per bdec_max streams if batched
        decoding is on, else one decode after another."""
        rs = [r for r in rs if not self.is_free("decode", r)]
        if not self.bdec:
            return sum(self.ex.est_decode_ms(self._ctx(r)) for r in rs)
        ctxs = [self._ctx(r) for r in rs]
        return sum(self.ex.est_bdecode_ms(ctxs[i:i + self.bdec_max]) for i in range(0, len(ctxs), self.bdec_max))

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
        if L.tokens[i] is None and L in self._dset:
            self._flush_decodes()
        if L.tokens[i] is None:
            self._drain(0)
        return L.tokens[i]

    def _prefill(self, r: Req) -> None:
        if not r.prefilling or not self.can_commit(r):
            return
        self._flush_decodes()                  # collected decodes run before any prompt work
        batched = any(b[0] is r for b in self._batch)
        if r.pos >= len(r.prompt):             # whole prompt collected: its token comes with the pass
            self._flush()
            return
        if self.reuse and not batched:
            if self._batch and self._might_reuse(r):
                self._flush()                  # reuse copies caches: never from or into unfinished work
            if self._follow_or_jump(r):
                return
        n = min(CHUNK, len(r.prompt) - r.pos)
        final = r.pos + n == len(r.prompt)     # only the last chunk's token is committed now
        if self.multi and n == CHUNK:
            self._collect(r, n, final)
            return
        self._flush()
        r.cache, tok_h = self.ex.prefill(r.cache, r.prompt[r.pos:r.pos + n], final=final,
                                         cap_hint=len(r.prompt) + r.out_n)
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
        self._flush()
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
        if self.bdec:
            self._collect_decode(r)
            return
        r.cache, tok_h = self.ex.decode(r.cache, r.next_input)
        r.next_input = tok_h
        r.computed_decodes += 1
        self.counters["decodes"] += 1
        self._issue(r, tok_h)

    # ------------------------------------------------------------------ batched decode
    def _collect_decode(self, r: Req) -> None:
        """Add r's next decode to the batched pass. Its token's place is reserved now (r.tokens gets None, so the
        policy sees the decode as done); the token itself is computed and emitted when the pass runs."""
        if r in self._dset or len(self._dbatch) >= self.bdec_max:
            self._flush_decodes()              # r's next input is a collected token / the pass is full
        cost = self.est_cost("decode", r)
        r.tokens.append(None)
        self._step_commits[r] += 1
        self._dbatch.append((r, len(r.tokens) - 1, self._why))
        self._dset.add(r)
        self.dpending_ms += cost
        r.last_commit_ms = self.now()          # provisional (estimated end of the pass), for the policy's clocks
        r.computed_decodes += 1
        self.counters["decodes"] += 1

    def _flush_decodes(self) -> None:
        if not self._dbatch:
            return
        batch, self._dbatch = self._dbatch, []
        self._dset = set()
        self.dpending_ms = 0.0
        toks = self.ex.decode_multi([(r.cache, r.next_input) for r, _, _ in batch])
        if len(batch) > 1:
            self.counters["bdecode_passes"] += 1
            self.counters["bdecode_rows"] += len(batch)
        for (r, i, why), tok_h in zip(batch, toks):
            r.next_input = tok_h
            tok = int(self.ex.to_host(tok_h))
            r.tokens[i] = tok
            self._emit(r.rid, tok)
            r.last_commit_ms = self.ex.now()
            if self.trace_on:
                self.trace.append(dict(t_ms=round(self.ex.now(), 3), step=self.step_no, ev="commit", rid=r.rid,
                                       n=i + 1, why=why, batch=len(batch)))
        release = getattr(self.ex, "release", None)
        late, self._late_release = self._late_release, []
        if release is not None:
            for r in late:
                release(r.cache)

    # ------------------------------------------------------------------ multi-chunk prefill
    def _collect(self, r: Req, n: int, final: bool) -> None:
        """Add one full chunk of r to the multi pass. Its prompt position advances now (so the policy picks the
        next chunk next), the K/V and token come when the pass runs. A prompt's last chunk runs the pass at once,
        so its first token is never held back."""
        if r.cache is None:
            r.cache = self.ex.new_cache()
        cost = self.est_cost("prefill", r)
        self._batch.append((r, r.prompt[r.pos:r.pos + n], final, self._why))
        self.pending_ms += cost
        r.pos += n
        if (final and not self.multi_finals) or len(self._batch) >= self.multi_max:
            self._flush()

    def _flush(self) -> None:
        if not self._batch:
            return
        batch, self._batch = self._batch, []
        self.pending_ms = 0.0
        toks = self.ex.prefill_multi([(r.cache, ids, final) for r, ids, final, _ in batch])
        if len(batch) > 1:
            self.counters["multi_passes"] += 1
            self.counters["multi_chunks"] += len(batch)
        ends = {}
        for (r, ids, final, why), tok_h in zip(batch, toks):
            ends[r] = ends.get(r, r.pos - sum(len(b[1]) for b in batch if b[0] is r)) + len(ids)
            r.computed_chunks += 1
            self.counters["chunks"] += 1
            if self.reuse:
                if self._prefix.setdefault(self._key(r, ends[r]), (r, tok_h))[0] is r:
                    self._version += 1
            self._why = why
            self._log("chunk", r, n=len(ids), multi=len(batch))
            if final:
                r.next_input = tok_h
                self._issue(r, tok_h)

    def _might_reuse(self, r: Req) -> bool:
        """Could _follow_or_jump act for r (identical prompt or stored prefix)? Then the batch must run first."""
        if r.leader is not None or (r.pos == 0 and self._identical_leader(r) is not None):
            return True
        return self._lookup(r)[0] > r.pos or any(b[0].prompt[:CHUNK] == r.prompt[:CHUNK] for b in self._batch)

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
