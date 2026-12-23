"""Scheduling policies. A policy is a generator: it yields ("prefill", req) or ("decode", req) one at a
time, and the engine runs each action before asking for the next, so the policy always sees fresh state
(for example a request that just finished its prefill, or the time already spent in this step).

BaselinePolicy is the reference engine from the brief. TwoClockPolicy is our mechanism.
"""
from __future__ import annotations

import math


class BaselinePolicy:
    """FIFO admission; each step decode one token for every already-decoding request in admission order,
    then one 128-token prefill chunk for the oldest request still in prefill."""

    name = "baseline"
    admit_mid_step = False

    def plan(self, eng):
        for r in [r for r in eng.active if r.decoding]:
            yield "decode", r, "baseline: decode every stream"
        pref = [r for r in eng.active if r.prefilling]
        if pref:
            yield "prefill", pref[0], "baseline: one chunk, oldest prefill"


class TwoClockPolicy:
    """Budgeted two-clock scheduler (our mechanism).

    Vocabulary
      * gap clock  - how long a running stream has waited since its last token.
      * TTFT clock - how long a new request has waited for its first token.
      * protected stream - a decoding request that was already streaming before every pending newcomer
        arrived (it is "established"), or that arrived no later than an established one (so nobody is
        treated worse than a request that arrived after it). Everything else that is decoding is a junior.

    Each step:
      0. Free work: prefix hits and copies from an identical earlier prompt cost ~0 GPU time, so they
         run first (they turn straight into first tokens).
      1. Gap clock: one decode for every protected stream, longest-waiting first.
      2. Starvation guard: a junior that is about to wait longer than `factor x baseline rhythm`
         gets a decode (baseline rhythm = one decode per stream plus one chunk).
      3. TTFT clock: prefill chunks for the oldest-arrived request still in prefill. At least one chunk
         per step; more only while the gap budget G allows. Requests that arrived together (within
         `tie_ms` of the oldest) are a cohort: their non-final chunks run before any of their final
         chunks, so they all start streaming at about the same time instead of the first starters
         waiting behind their peers' prefill (the start-up gap). Total prefill work is unchanged, so the
         cohort's last first token comes at about the same time. tie_ms < 0 turns this off.
         Only without batched decoding (cohort_bdec=False): with one pass serving every stream (rounds 13-15),
         starting the cohort together makes every pass 4+ rows wide and every gap a wide pass + a chunk, while
         staggered starts keep passes narrow. T4, strict trace P4 (4 steady x 768, 12 outputs): worst gap 73.6
         ms with the cohort rule vs 61.4 ms for the reference order on the same engine (round 24).
      4. Slot clock: if requests are queued because all 8 slots are full, spend leftover budget on the
         active request closest to finishing (shortest remaining first) so a slot frees sooner.
      5. Juniors, longest-waiting first, while the budget allows.

    Seniority tiers: among decoding streams, only those that arrived within `tier_ms` of the oldest one
    are protected, so streams that arrived later never lengthen the senior streams' rounds (they decode in
    the leftover budget, with the starvation guard as a backstop). Uses only observed arrival times.
    tier_ms < 0 turns this off.

    Gap budget G = protected decode round + one chunk: no protected stream should wait longer than one
    round of its peers plus one prefill chunk. Extra work fits only if the longest-waiting protected stream
    can still get its token within G, counting its own next decode (own_decode; before 18 Dec the check
    left that decode out, which let one extra decode into a round with a chunk, so the worst gap was
    c + 5d instead of the c + 4d floor; see docs/research-what-is-left.md, round 8). Costs come from the executor's online timing estimates,
    so the budget adapts to the machine. With no stream running, a step may prefill for up to
    `max_step_ms` (nobody's gap is at risk).
    """

    admit_mid_step = True

    def __init__(self, chunk_allowance: float = 1.0, min_chunks: int = 1, slot_freeing: bool = True,
                 seniority: bool = True, junior_factor: float = 3.0, junior_alone_factor: float = 1.5,
                 max_step_ms: float = 400.0, gap_floor_ms: float = 0.0, tie_ms: float = 50.0,
                 tier_ms: float = 50.0, own_decode: bool = True, ride_along: bool = True, ride_frac: float = 0.5,
                 junior_alone_factor_bdec: float = 1.0, cohort_bdec: bool = False, name: str = "twoclock"):
        self.chunk_allowance = chunk_allowance
        self.min_chunks = min_chunks
        self.slot_freeing = slot_freeing
        self.seniority = seniority
        self.junior_factor = junior_factor
        self.junior_alone_factor = junior_alone_factor
        self.max_step_ms = max_step_ms
        self.gap_floor_ms = gap_floor_ms
        self.tie_ms = tie_ms
        self.cohort_bdec = cohort_bdec      # keep the cohort rule when batched decoding is on (off: round 24)
        self.tier_ms = tier_ms
        self.own_decode = own_decode
        self.ride_along = ride_along
        self.ride_frac = ride_frac          # join only if one more row costs at most this share of a single decode
        # with batched decoding one pass serves every started stream for about the price of one decode, so while
        # nothing is protected yet (a cohort starting up) juniors are served sooner: shorter start-up gaps
        self.junior_alone_factor_bdec = junior_alone_factor_bdec
        self.name = name
        self.last = {}               # last step's decision inputs, for the trace / live check

    def _oldest_paid_prefill(self, eng):
        pref = [r for r in eng.active if r.prefilling and r.pos < len(r.prompt) and eng.can_commit(r)
                and not eng.is_free("prefill", r)]          # (pos == len: last chunk collected for a multi pass)
        if not pref:
            return None
        if self.tie_ms >= 0 and (self.cohort_bdec or not getattr(eng, "bdec", False)):
            a0 = min(r.arrival_ms for r in pref)
            cohort = [r for r in pref if r.arrival_ms <= a0 + self.tie_ms]
            early = [r for r in cohort if len(r.prompt) - r.pos > 128]
            if early:
                return min(early, key=lambda r: (r.arrival_ms, r.seq))
        return min(pref, key=lambda r: (r.arrival_ms, r.seq))

    def _free_work(self, eng):
        progress = True
        while progress:
            progress = False
            for r in list(eng.active):
                if r.prefilling and eng.can_commit(r) and eng.is_free("prefill", r):
                    before = (len(r.tokens), r.pos)
                    yield "prefill", r, "free: prefix reuse / identical prompt"
                    progress |= (len(r.tokens), r.pos) != before
                while (r.decoding and r.leader is not None and eng.can_commit(r)
                       and len(r.tokens) < len(r.leader.tokens)):
                    yield "decode", r, "free: copy identical prompt's token"
                    progress = True

    def _split(self, eng):
        decoders = [r for r in eng.active if r.decoding and not eng.is_free("decode", r)]
        if not self.seniority:
            return decoders, []
        pending = [r.arrival_ms for r in eng.active if r.prefilling] + [r.arrival_ms for r in eng.waiting]
        cut = min(pending) if pending else math.inf
        established = [r for r in decoders if r.first_commit_ms < cut]
        horizon = max((r.arrival_ms for r in established), default=-math.inf)
        protected = [r for r in decoders if r in established or r.arrival_ms <= horizon]
        if self.tier_ms >= 0 and protected:
            # Seniority tiers: only the oldest arrivals (within tier_ms of the oldest protected stream) are
            # protected; later arrivals are juniors even after their own prefill is done. They still progress
            # (junior budget and starvation guard) but no longer lengthen every round of the senior streams.
            a0 = min(r.arrival_ms for r in protected)
            protected = [r for r in protected if r.arrival_ms <= a0 + self.tier_ms]
        return protected, [r for r in decoders if r not in protected]

    def plan(self, eng):
        yield from self._free_work(eng)

        protected, _ = self._split(eng)
        round_ms = eng.est_round_ms(protected)
        probe = self._oldest_paid_prefill(eng)
        chunk_ms = eng.est_cost("prefill", probe) if probe else eng.ex.est_chunk_ms(128, 0)
        G = max(self.gap_floor_ms, round_ms + self.chunk_allowance * chunk_ms)
        t_step = eng.now()
        work_at_start = eng.counters["decodes"] + eng.counters["chunks"]
        self.last = dict(step=eng.step_no, budget_ms=round(G, 1), protected=[r.rid for r in protected],
                         round_ms=round(round_ms, 1), chunk_ms=round(chunk_ms, 1))

        def juniors():
            return [r for r in eng.active if r.decoding and r not in protected and not eng.is_free("decode", r)]

        def fits(cost):
            now = eng.now()
            if protected:   # the longest-waiting protected stream must still get its token within G
                r0 = min(protected, key=lambda r: r.last_commit_ms)
                # own_decode: its token arrives only after its own decode, which also takes time
                own = eng.est_cost("decode", r0) if self.own_decode else 0.0
                return now - r0.last_commit_ms + cost + own <= G + 1e-6
            if not juniors():
                return now - t_step + cost <= self.max_step_ms
            return now - t_step + cost <= G

        def overdue(upcoming_ms):
            js = juniors()
            if not js:
                return []
            factor = self.junior_factor if protected else (
                self.junior_alone_factor_bdec if getattr(eng, "bdec", False) else self.junior_alone_factor)
            wait = factor * (eng.est_round_ms(js) + round_ms + chunk_ms)
            now = eng.now()
            return [r for r in sorted(js, key=lambda r: r.last_commit_ms)
                    if eng.can_commit(r) and now - r.last_commit_ms + upcoming_ms >= wait]

        # 1. gap clock
        for r in sorted(protected, key=lambda r: r.last_commit_ms):
            if r.decoding and eng.can_commit(r):
                yield "decode", r, "gap clock: protected stream"
        # 2. starvation guard
        guarded = 0
        for r in overdue(0.0):
            yield "decode", r, "starvation guard: junior overdue"
            guarded += 1
        # 2b. ride-along (batched decoding only): once this step runs a decode pass, every other decoding stream
        #     joins it, because one more row costs a few ms where a separate decode costs a whole pass
        def ride():
            if self.ride_along and getattr(eng, "bdec", False) and getattr(eng, "_dbatch", None):
                for r in sorted(juniors(), key=lambda r: r.last_commit_ms):
                    if r.decoding and eng.can_commit(r) and r not in eng._dset and len(eng._dbatch) < eng.bdec_max \
                            and eng.est_cost("decode", r) <= self.ride_frac * eng.ex.est_decode_ms(eng._ctx(r)):
                        yield "decode", r, "ride-along: joins the batched decode pass"
        yield from ride()
        # 3. TTFT clock (if the guard already spent time this step, the first chunk must fit the budget too)
        chunks = 0 if not guarded else self.min_chunks
        while True:
            r = self._oldest_paid_prefill(eng)
            if r is None:
                break
            cost = eng.est_cost("prefill", r)
            if chunks >= self.min_chunks and not fits(cost):
                break
            for j in overdue(cost):
                yield "decode", j, "starvation guard: junior overdue"
            yield from ride()
            yield "prefill", r, "TTFT clock: oldest prefill" + (" (within budget)" if chunks else "")
            chunks += 1
            yield from self._free_work(eng)          # a finished prefill may make a later prefix free
        # 4. slot clock
        if self.slot_freeing:
            while eng.waiting and len([r for r in eng.active if not r.done]) >= eng.max_active:
                cands = [r for r in eng.active if r.decoding and eng.can_commit(r) and not eng.is_free("decode", r)]
                if not cands:
                    break
                r = min(cands, key=lambda r: (r.remaining, r.admit_seq))
                if not fits(eng.est_cost("decode", r)):
                    break
                yield "decode", r, "slot clock: finish shortest-remaining to free a slot"
        # 5. juniors within budget (if the step has run no forward pass yet, always run one, so a step
        #    never idles when a decode costs more than the budget, as on the T4 where decode > chunk)
        for r in sorted(juniors(), key=lambda r: r.last_commit_ms):
            if r.decoding and eng.can_commit(r):
                idle = eng.counters["decodes"] + eng.counters["chunks"] == work_at_start
                if not idle and not fits(eng.est_cost("decode", r)):
                    break
                yield "decode", r, "junior within budget"
