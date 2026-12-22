"""T4 probe (round 20): the three changes of round 20, each timed on and off on the real engine.

  1. First-chunk graph: a request's first chunk (empty cache) as one CUDA graph with attention inside
     (graphs.capture_first). Round 19b's profile: a first chunk took 29.9 ms against 26.3 ms for a second one,
     because the attention of a fresh prompt takes PyTorch's math path, ~470 extra kernel launches.
  2. Prompt chunks fill the decode shadow (shadow.fill), so a stream's first decode does not rebuild the shadow
     for the whole prompt. Round 19b's strict P4: the first batched passes took 32-33 ms against 21-24 ms at
     build time, and that slowness taught the scheduler a wrong pass cost.
  3. Output head on the last 16 rows (graphs.check_head_rows): fixed at build time, so only reported here, with
     the last-chunk time against the 32.97 ms of round 19b.
Every timing alternates on and off (2 warm-up rounds, then 5), and the first tokens must agree.

    python tools/probe_round20.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from bench.run_practice import load_target
    from dotc import shadow
    from dotc.model_ops import RealExecutor
    model, _ = load_target("cuda")
    t0 = time.time()
    ex = RealExecutor(model, "cuda", graphs=True)
    st = ex.graph_status
    log = []

    def say(s):
        print(s, flush=True)
        log.append(s)

    say(f"build {time.time() - t0:.0f} s, stages {st.get('build_s')}")
    say(f"first-chunk graph {st.get('first_graph')} ({st.get('first_graph_note')}); head on last rows "
        f"{st.get('head_rows')} ({st.get('head_rows_note')}); shadow fill {st.get('prefill_shadow')} "
        f"({st.get('prefill_shadow_note')}); decode shadow {st.get('shadow')}; batched decode {st.get('bdecode')}; "
        f"partial lengths {st.get('partial_lengths')}; calibration {st.get('calibration_ms')}")
    segs = [ex.seg128, *ex.partial.values()]
    first0, fill0 = ex.seg128.first, bool(st.get("prefill_shadow"))
    g = torch.Generator().manual_seed(5)
    V = model.config.vocab_size
    p768 = [torch.randint(1, V, (768,), generator=g).tolist() for _ in range(2)]
    p128 = torch.randint(1, V, (128,), generator=g).tolist()

    def set_first(on):
        ex.seg128.first = first0 if on else None

    def set_fill(on):
        for s in segs:
            s.prefill_shadow = bool(on and fill0)

    def prompt(ids, hint):
        cache, tok = None, None
        for s in range(0, len(ids), 128):
            cache, tok = ex.prefill(cache, ids[s:s + 128], final=s + 128 >= len(ids), cap_hint=hint)
        return cache, tok

    def ms_of(kinds):
        return [x[3] for x in ex.timing_log if x[0] in kinds]

    def case_first(on):
        set_first(on)
        out = {}
        for name, ids in (("128-token prompt", p128), ("768-token prompt", p768[0])):
            ex.timing_log.clear()
            cache, tok = prompt(ids, len(ids) + 16)
            t = ex.to_host(tok)
            ex.flush()
            out[name] = (sum(ms_of(("chunk", "chunk_nf"))), t)
            shadow.release(cache)
        set_first(True)
        return out

    def case_fill(on):
        set_fill(on)
        ex.timing_log.clear()
        c1, t1 = prompt(p768[0], 800)
        c2, t2 = prompt(p768[1], 800)
        pre = sum(ms_of(("chunk", "chunk_nf")))
        ex.flush()
        ex.timing_log.clear()
        a = ex.decode_multi([(c1, t1), (c2, t2)])                 # both streams' first decode
        b = ex.decode_multi([(c1, a[0]), (c2, a[1])])             # their second
        toks = (ex.to_host(a[0]), ex.to_host(a[1]), ex.to_host(b[0]), ex.to_host(b[1]))
        ex.flush()
        passes = [x[3] for x in ex.timing_log]
        shadow.release(c1)
        shadow.release(c2)
        set_fill(True)
        return dict(prefill=pre, first_pass=sum(passes[:len(passes) // 2]), second_pass=sum(passes[len(passes) // 2:]),
                    toks=toks)

    res = {"first": {"on": [], "off": []}, "fill": {"on": [], "off": []}}
    for rnd in range(7):
        for on in (True, False):
            r1, r2 = case_first(on), case_fill(on)
            if rnd >= 2:
                res["first"]["on" if on else "off"].append(r1)
                res["fill"]["on" if on else "off"].append(r2)
    med = lambda xs: statistics.median(xs)          # noqa: E731
    for name in ("128-token prompt", "768-token prompt"):
        on = med([r[name][0] for r in res["first"]["on"]])
        off = med([r[name][0] for r in res["first"]["off"]])
        same = len({r[name][1] for k in ("on", "off") for r in res["first"][k]}) == 1
        say(f"1. first-chunk graph, {name}: prefill {off:.2f} -> {on:.2f} ms (saves {off - on:.2f}); same token: {same}")
    for key, label in (("prefill", "two 768-token prompts, prefill"), ("first_pass", "first batched decode (2 streams)"),
                       ("second_pass", "second batched decode (2 streams)")):
        on = med([r[key] for r in res["fill"]["on"]])
        off = med([r[key] for r in res["fill"]["off"]])
        say(f"2. shadow fill, {label}: {off:.2f} -> {on:.2f} ms ({on - off:+.2f})")
    same = len({r["toks"] for k in ("on", "off") for r in res["fill"][k]}) == 1
    say(f"2. shadow fill: same tokens both ways: {same}")
    cal = st.get("calibration_ms") or {}
    say(f"3. head on last rows {st.get('head_rows')}: last chunk {cal.get('chunk')} ms, inner chunk "
        f"{cal.get('chunk_nf')} ms (round 19b: 32.97 / 24.96)")
    Path("results").mkdir(exist_ok=True)
    Path("results/round20_probe.json").write_text(json.dumps(dict(status={k: str(v) for k, v in st.items()},
                                                                  ab=res), indent=1, default=str))
    Path("results/round20_probe_log.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
