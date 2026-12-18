"""T4 probe: can a prefill chunk run AT THE SAME TIME as the running streams' decodes, with the same bits?

    python tools/probe_concurrency.py                # about 2-3 minutes on a T4
    python tools/probe_concurrency.py --green 12     # also try the chunk on a green context with 12 SMs (beta API)
    python tools/probe_concurrency.py --cpu-smoke    # tiny random model on CPU: plumbing only, no streams

Why: on the T4 the Pressure worst gap sits near a floor of one chunk plus four decodes (c + 4d, about 110-120 ms),
because the engine runs one forward pass at a time. Published single-GPU servers (Drift / PD-multiplexing,
Nexus, Bullet, NanoFlow) run prefill kernels and decode kernels concurrently, on separate CUDA streams or SM
partitions, WITHOUT changing the kernels. Every kernel then still does the same arithmetic on the same inputs,
so the tokens should be bit-identical; only the timing overlaps. If the T4 overlaps them well, a round of
"four decodes + one chunk" could take closer to max(4d, c) than 4d + c.

What it does
  1. Captures the decode graph and the chunk graph on two DIFFERENT capture streams (so they do not share
     cuBLAS's per-stream workspace) and runs the bitwise self-check on them.
  2. Scenario: 4 streams with 512-token prompts are decoding; a newcomer with a 768-token prompt arrives.
     Six rounds; each round = one decode per stream + one newcomer chunk (the last one computes its token).
  3. Runs the scenario sequentially (what the engine does now) and concurrently (chunk on stream B, decodes on
     stream A) in several flavours: equal priority, decode stream at high priority, chunk launched from a helper
     thread, and optionally the chunk on a green context with fewer SMs.
  4. Every flavour's tokens and final KV caches are compared bit for bit with the plain transformers forward
     (the oracle's way) and with the sequential run. Prints round times, the per-stream worst gap, and a verdict.

Nothing in the engine changes; this only measures whether building it is worth it.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import DynamicCache  # noqa: E402

from dotc.graphs import SegmentedForward, self_check  # noqa: E402

N_STEADY, STEADY_LEN, NEW_LEN, ROUNDS = 4, 512, 768, 6


def sctx(s):
    return torch.cuda.stream(s) if s is not None else contextlib.nullcontext()


def sync(dev):
    if dev.startswith("cuda"):
        torch.cuda.synchronize()


@torch.inference_mode()
def reference(model, dev, steady, newcomer):
    """Plain transformers forwards, one request at a time (the oracle's way)."""
    toks, caches = [], []
    for p in steady:
        c = None
        for s in range(0, len(p), 128):
            out = model(input_ids=torch.tensor([p[s:s + 128]], device=dev), past_key_values=c, use_cache=True)
            c = out.past_key_values
        t = out.logits[:, -1, :].argmax(-1, keepdim=True)
        seq = [int(t)]
        for _ in range(ROUNDS):
            out = model(input_ids=t, past_key_values=c, use_cache=True)
            c = out.past_key_values
            t = out.logits[:, -1, :].argmax(-1, keepdim=True)
            seq.append(int(t))
        toks.append(seq)
        caches.append(c)
    c = None
    for s in range(0, len(newcomer), 128):
        out = model(input_ids=torch.tensor([newcomer[s:s + 128]], device=dev), past_key_values=c, use_cache=True)
        c = out.past_key_values
    return toks, int(out.logits[:, -1, :].argmax(-1)), caches + [c]


@torch.inference_mode()
def scenario(model, dev, seg1, seg128, steady, newcomer, mode, sA=None, sB=None):
    """Prefill the steady streams (untimed), then ROUNDS rounds of 4 decodes + 1 newcomer chunk (timed)."""
    caches, toks, seqs = [], [], []
    with sctx(sA):
        for p in steady:
            c = DynamicCache(config=model.config)
            for s in range(0, len(p), 128):
                t, _ = seg128.run(c, torch.tensor([p[s:s + 128]], device=dev), s)
            caches.append(c)
            toks.append(t.clone())
            seqs.append([int(t.item())])
    chunks = [torch.tensor([newcomer[s:s + 128]], device=dev) for s in range(0, len(newcomer), 128)]
    nc = DynamicCache(config=model.config)
    sync(dev)
    commits = [[] for _ in steady]
    rounds, nc_tok = [], [None]
    t0 = time.perf_counter()

    def now():
        return (time.perf_counter() - t0) * 1000.0

    def decodes():
        with sctx(sA):
            for i in range(len(steady)):
                t, _ = seg1.run(caches[i], toks[i], caches[i].get_seq_length())
                toks[i] = t.clone()
                seqs[i].append(int(toks[i].item()))      # waits for stream A only
                commits[i].append(now())

    def chunk(k):
        with sctx(sB):
            final = k == len(chunks) - 1
            t, _ = seg128.run(nc, chunks[k], 128 * k, logits=final)
            if final:
                nc_tok[0] = t.clone()

    for k in range(len(chunks)):
        r0 = now()
        if mode == "sequential":
            decodes()
            chunk(k)
            sync(dev)
        elif mode == "thread":
            th = threading.Thread(target=chunk, args=(k,))
            th.start()
            decodes()
            th.join()
            sync(dev)
        else:                               # chunk queued first on stream B, then the decodes on stream A
            chunk(k)
            decodes()
            sync(dev)
        rounds.append(now() - r0)
    gaps = [max(b - a for a, b in zip(c, c[1:])) for c in commits]
    return dict(seqs=seqs, nc_tok=int(nc_tok[0].item()), caches=caches + [nc], round_ms=rounds, worst_gap_ms=gaps)


def same_caches(a, b):
    for ca, cb in zip(a, b):
        for la, lb in zip(ca.layers, cb.layers):
            if not (torch.equal(la.keys, lb.keys) and torch.equal(la.values, lb.values)):
                return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--green", type=int, default=0, help="also try the chunk on a green context with this many SMs")
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--out", default="results/concurrency_probe.json")
    a = ap.parse_args()
    if a.cpu_smoke:
        from tests.helpers import tiny_qwen
        model, dev = tiny_qwen(torch.float32), "cpu"
        a.reps = 1
    else:
        from bench.run_practice import load_target
        model, _ = load_target("cuda")
        dev = "cuda"
    cuda = dev.startswith("cuda")
    vocab = model.config.vocab_size
    g = torch.Generator().manual_seed(1)
    steady = [torch.randint(1, vocab, (STEADY_LEN,), generator=g).tolist() for _ in range(N_STEADY)]
    newcomer = torch.randint(1, vocab, (NEW_LEN,), generator=g).tolist()

    capA = torch.cuda.Stream() if cuda else None
    capB = torch.cuda.Stream() if cuda else None
    t = time.time()
    seg1 = SegmentedForward(model, 1, dev, cuda, capture_stream=capA)
    seg128 = SegmentedForward(model, 128, dev, cuda, capture_stream=capB)
    chk = self_check(model, dev, seg1, seg128)
    print(f"graphs on separate capture streams: built + self-check in {time.time() - t:.1f} s -> {chk}", flush=True)

    ref_toks, ref_nc, ref_caches = reference(model, dev, steady, newcomer)
    report = dict(gpu=torch.cuda.get_device_name(0) if cuda else "cpu", self_check=chk, modes={})

    flavours = [("sequential", "sequential", None, None)]
    if cuda:
        lo, hi = torch.cuda.Stream.priority_range()          # (lowest priority, highest priority)
        flavours += [
            ("concurrent, equal priority", "concurrent", torch.cuda.Stream(), torch.cuda.Stream()),
            ("concurrent, decode stream high priority", "concurrent",
             torch.cuda.Stream(priority=hi), torch.cuda.Stream(priority=lo)),
            ("concurrent, chunk from a helper thread", "thread",
             torch.cuda.Stream(priority=hi), torch.cuda.Stream(priority=lo)),
        ]
    else:
        flavours += [("concurrent (CPU: no streams)", "concurrent", None, None),
                     ("helper thread (CPU)", "thread", None, None)]

    def run_flavour(name, mode, sA, sB):
        res, exact = [], True
        for rep in range(a.reps + 1):                       # first repetition is a warmup
            r = scenario(model, dev, seg1, seg128, steady, newcomer, mode, sA, sB)
            ok = (r["seqs"] == ref_toks and r["nc_tok"] == ref_nc and same_caches(r["caches"], ref_caches))
            exact &= ok
            if rep:
                res.append(r)
        rm = statistics.median(x for r in res for x in r["round_ms"])
        gap = statistics.median(max(r["worst_gap_ms"]) for r in res)
        report["modes"][name] = dict(exact=exact, round_ms_median=round(rm, 2), worst_gap_ms_median=round(gap, 2),
                                     round_ms=[round(x, 2) for x in res[-1]["round_ms"]])
        print(f"{name:42s} round {rm:7.2f} ms   worst steady gap {gap:7.2f} ms   "
              f"{'EXACT' if exact else 'MISMATCH'}", flush=True)

    for name, mode, sA, sB in flavours:
        run_flavour(name, mode, sA, sB)

    if cuda and a.green:
        name = f"concurrent, chunk on a {a.green}-SM green context"
        try:
            from torch.cuda.green_contexts import GreenContext
            gc = GreenContext.create(num_sms=a.green)
            run_flavour(name, "concurrent", torch.cuda.Stream(), gc.Stream())
        except Exception as e:                               # beta API; may be unsupported on this GPU/driver
            report["modes"][name] = dict(error=repr(e)[:300])
            print(f"{name}: not available ({repr(e)[:200]})")

    seq = report["modes"]["sequential"]["round_ms_median"]
    best = min((v["round_ms_median"], k) for k, v in report["modes"].items()
               if v.get("exact") and k != "sequential" and "round_ms_median" in v)
    report["verdict"] = dict(sequential_round_ms=seq, best_concurrent=best[1], best_round_ms=best[0],
                             saving_pct=round(100 * (1 - best[0] / seq), 1),
                             all_exact=all(v.get("exact", True) for v in report["modes"].values()))
    print(f"\nsequential round {seq:.1f} ms -> best concurrent ({best[1]}) {best[0]:.1f} ms "
          f"({report['verdict']['saving_pct']}% shorter); all flavours exact: {report['verdict']['all_exact']}")
    print("Rule of thumb: worth building only if all flavours are EXACT and the round is >= 15% shorter.")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
