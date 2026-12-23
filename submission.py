"""Judge adapter for "Drafts on Two Clocks".

make_engine(context, variant) returns a fresh engine with step(arrivals, emit).
  variant "optimized": two-clock scheduler + prefix / identical-prompt reuse   (dotc/policy.py, dotc/engine.py)
  variant "ablation":  the same engine with the scheduler replaced by the reference baseline policy
                       (prefix reuse stays on), so the comparison isolates the scheduler.
  variant "baseline":  (our practice runs only) the reference engine: baseline policy, no reuse, plain
                       transformers forward (no CUDA graphs).
Set DOTC_GRAPHS=0 to switch the CUDA graphs off in optimized/ablation (for experiments), and DOTC_PIPELINE=1 to
switch on the experimental pipelined token readback (measured on the T4: no gain, so off by default).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotc import keepwarm as _keepwarm              # noqa: E402
from dotc.engine import Engine                      # noqa: E402
from dotc.model_ops import RealExecutor             # noqa: E402
from dotc.policy import BaselinePolicy, TwoClockPolicy  # noqa: E402


def make_engine(context, variant="optimized"):
    # optimized and ablation share the same executor (piecewise CUDA graphs on a GPU, after a bitwise
    # self-check), so the ablation still differs from optimized only in the scheduler.
    _keepwarm.stop_all()                  # a new replay: no keep-warm kernel of an earlier engine keeps running
    ex = RealExecutor(context.target, context.device, graphs=None if variant != "baseline" else False,
                      pipeline=None if variant != "baseline" else False)
    if variant == "optimized":
        policy, reuse = TwoClockPolicy(), True
    elif variant == "ablation":
        policy, reuse = BaselinePolicy(), True
    elif variant == "baseline":
        policy, reuse = BaselinePolicy(), False
    else:
        raise ValueError(f"unknown variant {variant!r}")
    return Engine(ex, policy, max_active=int(context.max_active), reuse=reuse,
                  trace=bool(os.environ.get("DOTC_TRACE")))
