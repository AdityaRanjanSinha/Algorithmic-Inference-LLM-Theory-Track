"""Practice replay driver that follows the participant brief's rules.

  * Before each step, pass every due arrival in scheduled-time order (ties: fixture order).
  * Streaming Pressure: requests that are not `steady` are held back until the first instant any
    steady stream commits its 4th token (the trigger); their arrival time becomes trigger + offset.
  * Timestamp every commit inside the emit callback.
  * If no admitted or queued work remains, wait until the next release.
  * Stop after the step that completes every request's token budget. 90 s limit.
  * Contract checks: known request id, int token, at most `output_tokens` tokens, at most 8 commits
    per request per step. A violation raises ContractViolation (the judge would zero the trace).

The same driver runs the real engine (wall clock) and the simulator (virtual clock).
"""
from __future__ import annotations

import time
from collections import defaultdict

TIMEOUT_MS = 90_000


class ContractViolation(RuntimeError):
    pass


class WallClock:
    def __init__(self):
        self.t0 = time.perf_counter()

    def now(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0

    def sleep_until(self, t_ms: float) -> None:
        d = (t_ms - self.now()) / 1000.0
        if d > 0:
            time.sleep(d)


def replay(fixture, engine, clock, on_step=None):
    """fixture: list of dicts with request_id, arrival_ms, prompt_ids, output_tokens, optional steady.
    Returns dict(token_ids, scheduled_arrival_ms, commit_ms, steady) keyed by request id."""
    is_pressure = any(r.get("steady") for r in fixture)
    order = {r["request_id"]: i for i, r in enumerate(fixture)}
    need = {r["request_id"]: int(r["output_tokens"]) for r in fixture}
    steady = {r["request_id"] for r in fixture if r.get("steady")}
    sched: dict[str, float] = {}
    held = []                                  # pressure requests waiting for the trigger
    for r in fixture:
        if is_pressure and not r.get("steady"):
            held.append(r)
        else:
            sched[r["request_id"]] = float(r["arrival_ms"])
    delivered: set[str] = set()
    tokens = defaultdict(list)
    commits = defaultdict(list)
    per_step = defaultdict(int)
    trigger = [None]
    start = clock.now()

    def emit(rid, tok):
        t = clock.now() - start
        if rid not in delivered:
            raise ContractViolation(f"emit for unknown or unreleased request {rid!r}")
        if type(tok) is not int:
            raise ContractViolation(f"token for {rid} is {type(tok).__name__}, not int")
        if len(tokens[rid]) >= need[rid]:
            raise ContractViolation(f"{rid} emitted more than output_tokens")
        per_step[rid] += 1
        if per_step[rid] > 8:
            raise ContractViolation(f"{rid} committed more than 8 tokens in one step")
        tokens[rid].append(tok)
        commits[rid].append(t)
        if (is_pressure and trigger[0] is None and rid in steady and len(tokens[rid]) == 4):
            trigger[0] = t
            for h in held:
                sched[h["request_id"]] = t + float(h["arrival_ms"])

    def unfinished_delivered():
        return any(len(tokens[r]) < need[r] for r in delivered)

    while True:
        now = clock.now() - start
        if now > TIMEOUT_MS:
            raise TimeoutError("replay exceeded 90 s")
        due = sorted((rid for rid, t in sched.items() if rid not in delivered and t <= now),
                     key=lambda rid: (sched[rid], order[rid]))
        if not due and not unfinished_delivered():
            pending = [t for rid, t in sched.items() if rid not in delivered]
            if not pending:
                if len(delivered) == len(fixture):
                    break
                raise RuntimeError("deadlock: nothing pending, nothing released")
            clock.sleep_until(start + min(pending))
            continue
        arrivals = []
        for rid in due:
            src = next(r for r in fixture if r["request_id"] == rid)
            arrivals.append(dict(request_id=rid, arrival_ms=sched[rid],
                                 prompt_ids=list(src["prompt_ids"]), output_tokens=need[rid]))
            delivered.add(rid)
        per_step.clear()
        engine.step(arrivals, emit)
        if on_step:
            on_step()
        if len(delivered) == len(fixture) and all(len(tokens[r]) == need[r] for r in need):
            break

    return dict(token_ids={r: tokens[r] for r in need},
                scheduled_arrival_ms={r: sched[r] for r in need},
                commit_ms={r: commits[r] for r in need},
                steady=sorted(steady, key=order.get))


def warmup_fixture():
    """The brief's warmup: two requests at time zero, 32 x token 17 and 160 x token 21, 3 tokens each."""
    return [dict(request_id="warm0", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
            dict(request_id="warm1", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3)]
