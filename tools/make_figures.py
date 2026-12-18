"""Figures for the report, drawn from the raw result files (no GPU needed).

    python tools/make_figures.py                      # reads results/practice.json (+ results/random_t4.json)
    python tools/make_figures.py --practice results/practice.json --out results/figures

Writes PNGs:
  pressure_gaps.png    every steady-stream gap over time, one panel per variant, worst gap labelled
  burst_ttft.png       time to first token of every Burst request, per variant, p95 labelled
  decision_strip.png   what the optimized engine ran around its worst Pressure gap (from the decision trace)
  random_points.png    official points per held-out random trace (if results/random_t4.json exists)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# Validated categorical slots 1-3 (light surface), always in this order: baseline, optimized, ablation.
COLOR = {"baseline": "#257de0", "optimized": "#f47230", "ablation": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
VARIANTS = ("baseline", "optimized", "ablation")


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def p95(v):
    v = sorted(v)
    return v[math.ceil(0.95 * len(v)) - 1]


def steady_ids():
    man = json.loads((ROOT / "bench" / "public-workloads.json").read_text())
    return [r["request_id"] for r in man["pressure"] if r.get("steady")]


def pressure_gaps(d, out):
    trials = d["workloads"]["pressure"]
    steady = steady_ids()
    fig, axes = plt.subplots(1, len(VARIANTS), figsize=(11, 3.4), sharey=True)
    for ax, v in zip(axes, VARIANTS):
        t = trials[v]["trials"][0]
        worst = (0, 0, "")
        for rid in steady:
            c = t["commit_ms"][rid]
            xs = [b / 1000 for b in c[1:]]
            ys = [b - a for a, b in zip(c, c[1:])]
            ax.plot(xs, ys, color=COLOR[v], linewidth=1.2, alpha=0.85)
            g = max(ys)
            if g > worst[0]:
                worst = (g, xs[ys.index(g)], rid)
        for rid, a in t["scheduled_arrival_ms"].items():
            if rid not in steady:
                ax.plot([a / 1000], [0], marker="|", color=INK2, markersize=8)
        ax.annotate(f"worst {worst[0]:.0f} ms", (worst[1], worst[0]), xytext=(6, 4), textcoords="offset points",
                    fontsize=8, color=INK)
        ax.set_title(v, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("time since replay start (s)", fontsize=8, color=INK2)
        style(ax)
    axes[0].set_ylabel("gap since previous token (ms)", fontsize=8, color=INK2)
    fig.suptitle("Streaming Pressure: every gap of the four steady streams (trial 1; ticks = newcomer arrivals)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "pressure_gaps.png", dpi=200)
    plt.close(fig)


def burst_ttft(d, out):
    trials = d["workloads"]["burst"]
    t0 = trials["baseline"]["trials"][0]
    order = sorted(t0["scheduled_arrival_ms"], key=lambda r: (t0["scheduled_arrival_ms"][r], r))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, v in enumerate(VARIANTS):
        t = trials[v]["trials"][0]
        ys = [(t["commit_ms"][r][0] - t["scheduled_arrival_ms"][r]) / 1000 for r in order]
        xs = [i + (k - 1) * 0.22 for i in range(len(order))]
        ax.bar(xs, ys, width=0.2, color=COLOR[v], label=v)
        q = p95(ys)
        ax.axhline(q, color=COLOR[v], linewidth=0.8, linestyle=(0, (3, 3)))
        ax.text(-0.55, q, f"p95 {v} {q:.2f} s", fontsize=7.5, color=INK, va="bottom", ha="left")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, fontsize=7.5)
    ax.set_xlabel("request (in arrival order)", fontsize=8, color=INK2)
    ax.set_ylabel("time to first token (s)", fontsize=8, color=INK2)
    ax.set_title("Burst: time to first token per request (trial 1)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.84))
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "burst_ttft.png", dpi=200)
    plt.close(fig)


def decision_strip(d, out):
    tr = d.get("decision_trace", {}).get("pressure")
    if isinstance(tr, dict):
        tr = tr.get("optimized")
    if not tr:
        return False
    steady = steady_ids()
    commits = {}
    for e in tr:
        if e["ev"] == "commit":
            commits.setdefault(e["rid"], []).append(e["t_ms"])
    worst = max(((b - a, a, b, rid) for rid in steady for a, b in zip(commits.get(rid, []), commits.get(rid, [])[1:])),
                default=None)
    if worst is None:
        return False
    g, a, b, wrid = worst
    lo, hi = a - 1.5 * g, b + 1.5 * g
    rids = sorted({e["rid"] for e in tr if lo <= e["t_ms"] <= hi}, key=lambda r: (r not in steady, r))
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(rids) + 1.2))
    for y, rid in enumerate(rids):
        for e in tr:
            if e["rid"] != rid or not lo <= e["t_ms"] <= hi:
                continue
            if e["ev"] == "commit":
                why = e.get("why", "")
                ax.plot([e["t_ms"]], [y], "o", markersize=4.5,
                        color=COLOR["optimized"] if "gap clock" in why else INK2)
            elif e["ev"] == "chunk":
                ax.plot([e["t_ms"]], [y], marker="s", markersize=6, color=COLOR["baseline"])
    ax.annotate("", xy=(b, rids.index(wrid)), xytext=(a, rids.index(wrid)),
                arrowprops=dict(arrowstyle="<->", color=INK, linewidth=0.8))
    ax.text((a + b) / 2, rids.index(wrid) + 0.25, f"worst gap {g:.0f} ms", fontsize=8, color=INK, ha="center")
    ax.set_yticks(range(len(rids)))
    ax.set_yticklabels(rids, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("engine time (ms)   orange dot = token from the gap clock, grey dot = other token, "
                  "blue square = prefill chunk finished", fontsize=7.5, color=INK2)
    ax.set_title("Optimized engine around its worst Pressure gap (decision trace)", fontsize=10, color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "decision_strip.png", dpi=200)
    plt.close(fig)
    return True


def random_points(path, out):
    if not path.exists():
        return False
    d = json.loads(path.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, fam in zip(axes, ("burst", "pressure")):
        rows = [t for t in d["traces"] if t["family"] == fam]
        xs = [str(t["seed"]) for t in rows]
        ys = [t["points"] for t in rows]
        ax.bar(xs, ys, width=0.6, color=COLOR["optimized"])
        for x, y, t in zip(xs, ys, rows):
            if y < 19.95:
                ax.text(x, y + 0.3, f"{y:.1f}\n(n={t['shape']['n']})", fontsize=7, color=INK, ha="center")
        ax.axhline(20, color=INK2, linewidth=0.8)
        ax.set_ylim(0, 23)
        ax.set_title(f"{fam}: mean {sum(ys) / len(ys):.2f} of 20", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("trace seed (held out from tuning)", fontsize=8, color=INK2)
        style(ax)
    axes[0].set_ylabel("official points (of 20)", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "random_points.png", dpi=200)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--practice", default=str(ROOT / "results" / "practice.json"))
    ap.add_argument("--random", default=str(ROOT / "results" / "random_t4.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "figures"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = json.loads(Path(a.practice).read_text())
    pressure_gaps(d, out)
    burst_ttft(d, out)
    made = ["pressure_gaps.png", "burst_ttft.png"]
    if decision_strip(d, out):
        made.append("decision_strip.png")
    if random_points(Path(a.random), out):
        made.append("random_points.png")
    print("wrote", ", ".join(str(out / m) for m in made))


if __name__ == "__main__":
    main()
