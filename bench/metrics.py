"""Metrics and the official scoring formula, computed from a replay result."""
from __future__ import annotations

import math
import statistics


def p95(values):
    """Nearest-rank p95: value at one-based index ceil(0.95 * n)."""
    v = sorted(values)
    return v[math.ceil(0.95 * len(v)) - 1]


def ttfts(run):
    return {r: run["commit_ms"][r][0] - run["scheduled_arrival_ms"][r] for r in run["commit_ms"]}


def worst_gaps(run, rids):
    out = {}
    for r in rids:
        c = run["commit_ms"][r]
        out[r] = max((b - a for a, b in zip(c, c[1:])), default=0.0)
    return out


def makespan(run):
    last = max(c[-1] for c in run["commit_ms"].values())
    return last - min(run["scheduled_arrival_ms"].values())


def exact_fraction(run, oracle):
    ok = sum(run["token_ids"][r] == oracle[r] for r in oracle)
    return ok / len(oracle)


def first_mismatch(run, oracle):
    """For debugging: (request, position, got, expected) of the first differing token, or None."""
    for r, want in oracle.items():
        got = run["token_ids"][r]
        for i, (g, w) in enumerate(zip(got, want)):
            if g != w:
                return r, i, g, w
        if len(got) != len(want):
            return r, min(len(got), len(want)), None, None
    return None


def summarize(run, oracle=None, family="burst"):
    t = ttfts(run)
    s = dict(p95_ttft_ms=p95(t.values()), makespan_ms=makespan(run), max_ttft_ms=max(t.values()))
    if family == "pressure":
        g = worst_gaps(run, run["steady"])
        s["p95_worst_gap_ms"] = p95(g.values())
    if oracle is not None:
        s["exact_fraction"] = exact_fraction(run, oracle)
    return s


def primary(family):
    return "p95_ttft_ms" if family == "burst" else "p95_worst_gap_ms"


def trace_points(base_trials, opt_trials, family):
    """Official per-trace latency points (out of 20) from three baseline and three optimized
    summaries, with the exactness gate and the 125% guards."""
    med = lambda trials, k: statistics.median(t[k] for t in trials)
    if any(t.get("exact_fraction", 1.0) < 1.0 for t in opt_trials):
        return 0.0, "inexact"
    if med(opt_trials, "makespan_ms") > 1.25 * med(base_trials, "makespan_ms"):
        return 0.0, "makespan guard"
    if family == "pressure" and med(opt_trials, "p95_ttft_ms") > 1.25 * med(base_trials, "p95_ttft_ms"):
        return 0.0, "TTFT guard"
    B = med(base_trials, primary(family))
    T = med(opt_trials, primary(family))
    return 20.0 * min(1.0, B / (2.0 * max(0.001, T))), "ok"


def worst_gap_contents(steady, trace):
    """From an engine decision trace: the worst gap between two commits of a steady stream, and every forward
    pass the engine ran inside it. Returns (gap_ms, stream, token_index, events) or None. Events are compact
    strings like "decode s1 (gap clock: protected stream)" or "chunk d0 (128 tokens)"."""
    commits = {}
    for e in trace:
        if e["ev"] == "commit":
            commits.setdefault(e["rid"], []).append(e["t_ms"])
    worst = max(((b - a, rid, i) for rid in steady for i, (a, b) in enumerate(zip(commits.get(rid, []),
                                                                                commits.get(rid, [])[1:]))),
                default=None)
    if worst is None:
        return None
    g, rid, i = worst
    a, b = commits[rid][i], commits[rid][i + 1]
    ev = []
    for e in trace:
        if a < e["t_ms"] <= b:
            if e["ev"] == "chunk":
                ev.append(f"chunk {e['rid']} ({e.get('n')} tokens)")
            elif e["ev"] == "commit" and not str(e.get("why", "")).startswith(("TTFT clock", "free")):
                ev.append(f"decode {e['rid']} ({e.get('why', '')})")
            elif e["ev"] == "prefix_hit":
                ev.append(f"prefix hit {e['rid']}")
    return round(g, 1), rid, i, ev
