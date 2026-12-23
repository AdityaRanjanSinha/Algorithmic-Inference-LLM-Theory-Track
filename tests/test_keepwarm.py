"""Keep-warm hooks (dotc/keepwarm.py): when the engine starts and stops the idle kernel. CPU only: the kernel
itself needs a GPU and is checked on the T4 (tools/check_keepwarm.py)."""
import gc

from dotc.engine import Engine
from dotc.policy import TwoClockPolicy
from dotc.sim import CostModel, SimExecutor, VirtualClock
from bench.driver import replay
from submission import make_engine
from tests.helpers import context, tiny_qwen


class Recording(SimExecutor):
    def __init__(self, clock, cost, log):
        super().__init__(clock, cost)
        self.log = log

    def on_step(self):
        self.log.append(("step", self.now()))

    def on_idle(self):
        self.log.append(("idle", self.now()))


def _fx():
    # two requests 3 s apart: the engine runs out of work in between, so the driver waits
    return [dict(request_id="a", arrival_ms=0, prompt_ids=list(range(1, 60)), output_tokens=3),
            dict(request_id="b", arrival_ms=3000, prompt_ids=list(range(5, 300)), output_tokens=2)]


def test_idle_hooks_order():
    log, clock = [], VirtualClock()
    eng = Engine(Recording(clock, CostModel(), log), TwoClockPolicy())
    assert log == [("idle", 0.0)]                       # before the first release the driver may wait
    run = replay(_fx(), eng, clock)
    kinds = [k for k, _ in log]
    # every step starts with on_step; on_idle only after a step that leaves nothing admitted or queued
    assert kinds.count("step") == eng.counters["steps"]
    assert eng.counters["idle_waits"] == 2              # after "a" finishes, and after the last step
    idles = [t for k, t in log[1:] if k == "idle"]
    assert idles[0] < 3000 and idles[1] > 3000
    # the wait between them: no step ran while idle, and the next step began at "b"'s release
    i = kinds.index("idle", 1)
    assert kinds[i + 1] == "step" and log[i + 1][1] >= 3000
    assert set(run["token_ids"]) == {"a", "b"}


def test_dropped_engine_stops_kernel():
    log, clock = [], VirtualClock()
    eng = Engine(Recording(clock, CostModel(), log), TwoClockPolicy())
    del eng
    gc.collect()
    assert log[-1][0] == "step"                         # the finalizer called on_step, which stops the kernel


def test_no_kernel_on_cpu_or_baseline():
    ctx = context(tiny_qwen())
    for v in ("baseline", "optimized", "ablation"):
        e = make_engine(ctx, v)
        assert e.ex.warm is None                        # CPU: no GPU kernel; baseline: never
    assert make_engine(ctx, "optimized").ex.graph_status.get("keepwarm", False) is False
