"""Print what the engine did during the worst steady-stream gap (simulator)."""
import sys
from bench.driver import replay
from bench.traces import synthetic_public, random_pressure
from dotc.engine import Engine
from dotc.policy import TwoClockPolicy, BaselinePolicy
from dotc.sim import CostModel, SimExecutor, VirtualClock


def inspect(fx, policy, reuse=True):
    clock = VirtualClock()
    log = []

    class LEx(SimExecutor):
        def prefill(s, c, ids, final=True, cap_hint=0):
            t = clock.now(); r = super().prefill(c, ids, final); log.append((round(t), 'chunk', len(ids))); return r

        def decode(s, c, tok):
            t = clock.now(); r = super().decode(c, tok); log.append((round(t), 'dec', len(c))); return r

    eng = Engine(LEx(clock, CostModel()), policy, reuse=reuse, trace=True)
    run = replay(fx, eng, clock)
    worst = []
    for rid in run['steady']:
        c = run['commit_ms'][rid]
        g = max((b - a, i) for i, (a, b) in enumerate(zip(c, c[1:])))
        worst.append((g[0], rid, g[1]))
    g, rid, i = max(worst)
    c = run['commit_ms'][rid]
    print(f"worst gap {g:.0f} ms on {rid} between token {i} and {i+1} at t={c[i]:.0f}")
    for e in log:
        if c[i] - 1 <= e[0] <= c[i + 1]:
            print("  ", e)
    return run


if __name__ == "__main__":
    pb, pp = synthetic_public()
    inspect(pp, TwoClockPolicy(seniority=True))
