"""T4 probe (round 23, measurement only): could a fast but inexact pass give the first token early, safely?

Idea: for a long lone prompt the first token waits for all of its 128-token chunks (6 chunks = ~150 ms at 768
tokens). One whole-prompt pass is faster (round 18 ceiling ~1.2x) but its logits differ slightly from the chunked
ones that define the exact answer, so its top token can differ. If the gap between the best and second-best
logit ("margin") is far bigger than any difference the fast pass ever shows, the token cannot have changed, and it
could be sent early while the exact chunks still run (they are needed for the cache anyway).

This probe measures, over many prompts built like the benchmark's (public records text, cut to a length) and
some random-token prompts:
  delta    max |logit_fast - logit_exact| over the whole vocabulary, last position
  margin   top1 - top2 of the fast logits (what a gate could see)
  flips    prompts where the fast top token != the exact one
  gate     for thresholds T: share of prompts with margin > T and flips among them
  time     first token: engine chunked path vs one eager whole-prompt pass
Nothing in the engine changes. A wrong first token is a correctness loss, so only a gate with zero flips and a
huge safety factor (margin >> worst delta) would be worth building.

    python tools/probe_early_token.py [--n 240]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

THRESH = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0)


def text_prompts(n, seed):
    """Like bench/prepare_inputs.prepare: a rotation of the records, repeated, cut to a length in 129-768."""
    from transformers import AutoTokenizer
    from bench.prepare_inputs import PUBLIC_DATA, TARGET, TARGET_REVISION
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    m = json.loads(PUBLIC_DATA.read_text(encoding="utf-8"))
    rec = m["records"]
    enc = [tok.encode(m["common"] + "\n".join(rec[i:] + rec[:i]) + "\nNext entry:", add_special_tokens=False)
           for i in range(len(rec))]
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        ids = enc[int(torch.randint(len(enc), (1,), generator=g))]
        L = int(torch.randint(129, 769, (1,), generator=g))
        out.append((ids * ((L + len(ids) - 1) // len(ids)))[:L])
    return out


@torch.inference_mode()
def logits_chunked(model, ids, device, chunk=128):
    cache = None
    for s in range(0, len(ids), chunk):
        x = torch.tensor([ids[s:s + chunk]], device=device)
        out = model(input_ids=x, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
    return out.logits[0, -1].float()


@torch.inference_mode()
def logits_bulk(model, ids, device):
    out = model(input_ids=torch.tensor([ids], device=device), use_cache=True)
    return out.logits[0, -1].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-engine", action="store_true", help="skip the engine timing (CPU smoke test)")
    a = ap.parse_args()
    dev = a.device
    if dev == "cpu":
        from tests.helpers import tiny_qwen                                 # CPU smoke: random tiny Qwen2
        model = tiny_qwen()
        V = model.config.vocab_size
        g = torch.Generator().manual_seed(1)
        sets = {"random": [torch.randint(1, V, (int(L),), generator=g).tolist()
                           for L in torch.randint(129, 300, (a.n,), generator=g)]}
    else:
        from bench.run_practice import load_target
        model, _ = load_target(dev)
        V = model.config.vocab_size
        g = torch.Generator().manual_seed(7)
        sets = {"text": text_prompts(a.n, 5),
                "random": [torch.randint(1, V, (int(L),), generator=g).tolist()
                           for L in torch.randint(129, 769, (a.n // 4,), generator=g)]}
    log, res = [], {}

    def say(s):
        print(s, flush=True)
        log.append(s)

    for name, prompts in sets.items():
        rows = []
        for ids in prompts:
            e = logits_chunked(model, ids, dev)
            f = logits_bulk(model, ids, dev)
            top2 = torch.topk(f, 2)
            et = int(e.argmax())
            rows.append(dict(L=len(ids), delta=float((f - e).abs().max()),
                             delta_top=float((f[et] - e[et]).abs()),
                             margin=float(top2.values[0] - top2.values[1]),
                             exact_margin=float(torch.topk(e, 2).values.diff().abs()),
                             flip=int(top2.indices[0]) != et))
        d = sorted(r["delta"] for r in rows)
        flips = sum(r["flip"] for r in rows)
        say(f"[{name}] {len(rows)} prompts, lengths {min(r['L'] for r in rows)}-{max(r['L'] for r in rows)}: "
            f"flips {flips}; max|dlogit| median {statistics.median(d):.4f}, p99 {d[int(0.99 * (len(d) - 1))]:.4f}, "
            f"max {d[-1]:.4f}")
        gate = {}
        for T in THRESH:
            ok = [r for r in rows if r["margin"] > T]
            gate[T] = dict(pass_rate=round(len(ok) / len(rows), 3), flips=sum(r["flip"] for r in ok),
                           safety=round(T / d[-1], 1) if d[-1] > 0 else None)
            say(f"  gate margin > {T:4.2f}: passes {len(ok):4d}/{len(rows)} ({100 * len(ok) / len(rows):5.1f}%), "
                f"flips among them {gate[T]['flips']}, threshold / worst delta = {gate[T]['safety']}")
        m = sorted(r["margin"] for r in rows)
        say(f"  fast-pass margin quartiles {m[len(m) // 4]:.3f} / {statistics.median(m):.3f} / {m[3 * len(m) // 4]:.3f}")
        res[name] = dict(rows=rows, gate={str(k): v for k, v in gate.items()})

    if dev != "cpu" and not a.no_engine:
        from dotc.model_ops import RealExecutor
        ex = RealExecutor(model, dev)
        tim = {}
        for L in (256, 512, 768):
            ids = sets["text"][0] * 4
            ids = ids[:L]

            def chunked():
                cache, tok = None, None
                for s in range(0, L, 128):
                    cache, tok = ex.prefill(cache, ids[s:s + 128], final=s + 128 >= L)
                return int(tok.item())

            def bulk():
                return int(logits_bulk(model, ids, dev).argmax())

            def t(fn, n=7):
                for _ in range(2):
                    fn()
                xs = []
                for _ in range(n):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    fn()
                    xs.append((time.perf_counter() - t0) * 1e3)
                ex.flush()
                return statistics.median(xs)
            tim[L] = dict(engine_chunked_ms=round(t(chunked), 2), eager_bulk_ms=round(t(bulk), 2))
            say(f"first token at {L} tokens: engine chunked {tim[L]['engine_chunked_ms']:.2f} ms, "
                f"one eager whole-prompt pass {tim[L]['eager_bulk_ms']:.2f} ms")
        res["timing"] = tim
    Path("results").mkdir(exist_ok=True)
    tag = "" if dev != "cpu" else "_cpu"
    Path(f"results/early_token_probe{tag}.json").write_text(json.dumps(res, indent=1))
    Path(f"results/early_token_probe{tag}_log.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
