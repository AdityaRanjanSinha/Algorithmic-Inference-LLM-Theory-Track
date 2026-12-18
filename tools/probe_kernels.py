"""T4 probe (round 9): where does a decode's time go, and can streams share weights through the L2 cache exactly?

    python tools/probe_kernels.py              # about 2-3 minutes on a T4
    python tools/probe_kernels.py --cpu-smoke  # tiny random model on CPU: plumbing only (no graphs, no timing)

Why: the weak traces left are Pressure traces with 4 steady streams + 1 newcomer, where the worst gap sits at
the floor c + 4d (one prefill chunk plus four single-stream decodes). Scheduling cannot move below that floor
(round 9 simulator checks), so only a cheaper decode d or chunk c can. A decode must keep the oracle's exact
kernels, so the question is what ELSE is in the 19-21 ms besides reading the 3.1 GB of weights.

Part A - profile. One decode at context ~600 and one 128-token chunk, under torch.profiler: GPU busy time vs
         wall time (idle gaps = CPU launch overhead or syncs), and the GPU time per kind of kernel (matrix
         multiplies, attention, KV-cache concatenation, elementwise, reductions). Plus decode time at several
         context lengths.

Part B - exactness of blocked matrix-vector products. A decode multiplies one row by each weight matrix
         (q/k/v/o, gate/up/down, output head). Is output element i bitwise the same if we multiply by a slice
         of the matrix's rows (a block) instead of the whole matrix? If yes for a block size, the block can be
         computed for stream 1, then immediately for streams 2, 3, 4 while it is still in the 4 MB L2 cache,
         with every stream still getting exactly the oracle's numbers. Tested with the real weights and real
         activations, plus random ones.

Part C - is it faster? All matrix-vector products of one decode round of 4 streams (28 layers + output head),
         captured as CUDA graphs: one stream after another (what the engine does today) vs block by block,
         4 streams per block (blocks of about 1, 2 and 3 MB), using only block sizes that Part B found exact.
         The T4 reads ~236 GB/s from memory but ~1,270 GB/s from L2 (Jia et al. 2019), so in theory 3 of the
         4 weight reads could become L2 hits.

Nothing in the engine changes. Writes results/kernel_probe.json.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DOTC_PARTIAL", "0")          # the probe needs only the decode and 128-chunk graphs

LIN = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def linears(model, i):
    L = model.model.layers[i]
    return {"q_proj": L.self_attn.q_proj, "k_proj": L.self_attn.k_proj, "v_proj": L.self_attn.v_proj,
            "o_proj": L.self_attn.o_proj, "gate_proj": L.mlp.gate_proj, "up_proj": L.mlp.up_proj,
            "down_proj": L.mlp.down_proj}


def kind_of(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("gemv", "gemm", "xmma", "cutlass", "sgemm", "hgemm", "s16816", "s1688", "splitk",
                            "cublas", "ampere_", "turing_", "volta_", "sm75", "dot_kernel")):
        return "matmul (weights)"
    if any(k in n for k in ("fmha", "attention", "softmax", "flash", "efficient")):
        return "attention"
    if "cat" in n and ("batched" in n or "array" in n):
        return "kv-cache concat / copy"
    if any(k in n for k in ("reduce", "argmax", "norm")):
        return "reductions (norm, argmax)"
    if any(k in n for k in ("elementwise", "vectorized", "unrolled", "copy", "fill")):
        return "elementwise / copies"
    return "other"


# ----------------------------------------------------------------------------------------------- Part A
def profile_part(ex, model, dev, smoke):
    from torch.profiler import ProfilerActivity, profile
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, model.config.vocab_size, (600 if not smoke else 40,), generator=g).tolist()
    cache, tok = None, None
    for a in range(0, len(ids), 128):
        cache, tok = ex.prefill(cache, ids[a:a + 128], final=a + 128 >= len(ids))
    tok = ex.materialize(tok) if hasattr(ex, "materialize") else tok
    for _ in range(5):
        cache, tok = ex.decode(cache, tok)
        ex.to_host(tok)

    def sync():
        if dev.startswith("cuda"):
            torch.cuda.synchronize()

    out = {}
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev.startswith("cuda") else [])
    for label, fn, reps in (("decode at context ~600", lambda: ex.decode(cache, tok), 10),):
        sync()
        t0 = time.perf_counter()
        for _ in range(reps):
            c2, t2 = fn()
            ex.to_host(t2)
        sync()
        wall = (time.perf_counter() - t0) * 1000 / reps
        with profile(activities=acts) as prof:
            for _ in range(reps):
                c2, t2 = fn()
                ex.to_host(t2)
            sync()
        out[label] = summarize_prof(prof, reps, wall)
        # undo the extra tokens appended to the cache by the profiled decodes (keeps context ~constant)
    # a 128-token chunk at context ~600 (on a copy of the cache, inner chunk with and without the output head)
    for label, final in (("128-token chunk, final (with output head)", True),
                         ("128-token chunk, inner (output head skipped)", False)):
        if smoke:
            continue
        chunk = torch.randint(1, model.config.vocab_size, (128,), generator=g).tolist()
        times, profs = [], None
        for rep in range(4):
            c3 = ex.clone(cache, cache.get_seq_length()) if hasattr(ex, "clone") else cache
            sync()
            t0 = time.perf_counter()
            if rep < 3:
                _, t3 = ex.prefill(c3, chunk, final=final)
                if final:
                    ex.to_host(t3)
                sync()
                times.append((time.perf_counter() - t0) * 1000)
            else:
                with profile(activities=acts) as prof:
                    _, t3 = ex.prefill(c3, chunk, final=final)
                    if final:
                        ex.to_host(t3)
                    sync()
                profs = prof
        out[label] = summarize_prof(profs, 1, statistics.median(times))
    # decode time vs context length
    ctxs = {}
    if not smoke:
        for L in (64, 300, 600, 830):
            idsL = torch.randint(1, model.config.vocab_size, (L,), generator=g).tolist()
            c, t = None, None
            for a in range(0, L, 128):
                c, t = ex.prefill(c, idsL[a:a + 128], final=a + 128 >= L)
            t = ex.materialize(t)
            for _ in range(3):
                c, t = ex.decode(c, t)
                ex.to_host(t)
            sync()
            ts = []
            for _ in range(8):
                t0 = time.perf_counter()
                c, t = ex.decode(c, t)
                ex.to_host(t)
                ts.append((time.perf_counter() - t0) * 1000)
            ctxs[L] = round(statistics.median(ts), 2)
    out["decode_ms_by_context"] = ctxs
    return out


def summarize_prof(prof, reps, wall_ms):
    if prof is None:
        return {}
    kern = [e for e in prof.events() if getattr(e, "device_type", None) is not None
            and str(e.device_type).endswith("CUDA") and e.time_range.end > e.time_range.start]
    res = {"wall_ms": round(wall_ms, 2), "kernels_per_run": round(len(kern) / reps, 1)}
    if not kern:
        res["note"] = "no GPU kernel events recorded"
        return res
    iv = sorted((e.time_range.start, e.time_range.end) for e in kern)
    busy, cur_s, cur_e = 0.0, iv[0][0], iv[0][1]
    for s, e in iv[1:]:
        if s > cur_e:
            busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    span = (iv[-1][1] - iv[0][0]) / 1000 / reps
    res["gpu_busy_ms"] = round(busy / 1000 / reps, 2)
    res["gpu_span_ms"] = round(span, 2)
    res["gpu_idle_inside_span_ms"] = round(span - busy / 1000 / reps, 2)
    by_kind, by_name = {}, {}
    for e in kern:
        d = (e.time_range.end - e.time_range.start) / 1000 / reps
        by_kind[kind_of(e.name)] = by_kind.get(kind_of(e.name), 0.0) + d
        by_name[e.name[:90]] = by_name.get(e.name[:90], 0.0) + d
    res["gpu_ms_by_kind"] = {k: round(v, 2) for k, v in sorted(by_kind.items(), key=lambda kv: -kv[1])}
    res["top_kernels_ms"] = [[k, round(v, 3)] for k, v in sorted(by_name.items(), key=lambda kv: -kv[1])[:12]]
    return res


# ----------------------------------------------------------------------------------------------- Part B
def block_rows_candidates(N):
    rows, d = [], 2
    while N // d >= 64:
        if N % d == 0:
            rows.append(N // d)
        d *= 2
    return rows


@torch.inference_mode()
def real_inputs(model, dev, n_layers=(0, None, -1)):
    """Inputs of every linear in a few layers during one real decode step (plain transformers forward)."""
    from transformers import DynamicCache
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(1, model.config.vocab_size, (1, 200), generator=g).to(dev)
    cache = DynamicCache(config=model.config)
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    tok = out.logits[:, -1:].argmax(-1)
    nl = len(model.model.layers)
    layers = sorted({(i if i is not None else nl // 2) % nl for i in n_layers})
    caught, hooks = {}, []
    for i in layers:
        for nm, mod in linears(model, i).items():
            hooks.append(mod.register_forward_pre_hook(
                lambda m, a, key=(i, nm): caught.__setitem__(key, a[0].detach().reshape(-1, a[0].shape[-1])[-1:].clone())))
    hooks.append(model.lm_head.register_forward_pre_hook(
        lambda m, a: caught.__setitem__((-1, "lm_head"), a[0].detach().reshape(-1, a[0].shape[-1])[-1:].clone())))
    model(input_ids=tok, past_key_values=cache, use_cache=True)
    for h in hooks:
        h.remove()
    return layers, caught


@torch.inference_mode()
def blocking_part(model, dev, n_random=12):
    layers, caught = real_inputs(model, dev)
    mods = [((i, nm), mod) for i in layers for nm, mod in linears(model, i).items()]
    mods.append(((-1, "lm_head"), model.lm_head))
    res = {}
    for key, mod in mods:
        W, b = mod.weight, mod.bias
        N, K = W.shape
        xs = [caught[key]] + [torch.randn(1, K, device=dev, dtype=W.dtype) * caught[key].float().std().to(W.dtype)
                              for _ in range(n_random)]
        name = f"layer{key[0]}.{key[1]}" if key[0] >= 0 else "lm_head"
        row = {"shape": [N, K], "mib": round(N * K * 2 / 2 ** 20, 2), "exact_block_rows": [], "inexact_block_rows": []}
        fulls = [F.linear(x, W, b) for x in xs]
        for rows in block_rows_candidates(N):
            ok = True
            for x, full in zip(xs, fulls):
                parts = [F.linear(x, W[a:a + rows], None if b is None else b[a:a + rows]) for a in range(0, N, rows)]
                if not torch.equal(torch.cat(parts, dim=-1), full):
                    ok = False
                    break
            (row["exact_block_rows"] if ok else row["inexact_block_rows"]).append(rows)
        res[name] = row
    return res


# ----------------------------------------------------------------------------------------------- Part C
def pick_rows(N, K, target_mib, exact_rows):
    """Largest exact block (in rows) whose size is at most target_mib; None = no exact block that small."""
    best = None
    for rows in exact_rows:
        if rows * K * 2 / 2 ** 20 <= target_mib and (best is None or rows > best):
            best = rows
    return best


@torch.inference_mode()
def timing_part(model, dev, exact, n_streams=4):
    """GEMV-only time of one decode round for n streams: sequential vs L2-blocked interleave."""
    nl = len(model.model.layers)
    # which block sizes are exact for each linear type (use the mid layer's verdict, all layers share shapes)
    mid = nl // 2
    rows_ok = {nm: set(exact.get(f"layer{mid}.{nm}", {}).get("exact_block_rows", [])) &
                   set(exact.get(f"layer0.{nm}", {}).get("exact_block_rows", [])) for nm in LIN}
    rows_ok["lm_head"] = set(exact.get("lm_head", {}).get("exact_block_rows", []))
    work = []                      # (W, b) per linear, in decode order
    for i in range(nl):
        for nm, mod in linears(model, i).items():
            work.append((nm, mod.weight, mod.bias))
    work.append(("lm_head", model.lm_head.weight, None))
    xs = {K: [torch.randn(1, K, device=dev, dtype=torch.float16) for _ in range(n_streams)]
          for K in {w.shape[1] for _, w, _ in work}}

    def plan(target_mib):
        ops = []
        if target_mib is None:                                  # today: one stream after another
            for s in range(n_streams):
                for nm, W, b in work:
                    ops.append((W, b, s))
            return ops, 0
        blocked = 0
        for nm, W, b in work:
            N, K = W.shape
            if N * K * 2 / 2 ** 20 <= target_mib:               # fits in L2 as a whole: just interleave
                for s in range(n_streams):
                    ops.append((W, b, s))
                continue
            rows = pick_rows(N, K, target_mib, rows_ok.get(nm, ()))
            if rows is None:                                    # no exact block: keep it whole, interleaved
                for s in range(n_streams):
                    ops.append((W, b, s))
                continue
            blocked += 1
            for a in range(0, N, rows):
                for s in range(n_streams):
                    ops.append((W[a:a + rows], None if b is None else b[a:a + rows], s))
        return ops, blocked

    def run_ops(ops):
        for W, b, s in ops:
            F.linear(xs[W.shape[1]][s], W, b)

    out = {}
    for label, target in (("one stream after another (today)", None), ("interleaved, whole matrices", 0.0),
                          ("interleaved, ~1 MiB blocks", 1.0), ("interleaved, ~2 MiB blocks", 2.0),
                          ("interleaved, ~3 MiB blocks", 3.0)):
        ops, blocked = plan(target)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                run_ops(ops)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_ops(ops)
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(10):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            g.replay()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        out[label] = {"round_ms": round(statistics.median(ts), 2), "kernels": len(ops),
                      "blocked_matrix_types": blocked}
        del g
        torch.cuda.empty_cache()
    base = out["one stream after another (today)"]["round_ms"]
    for v in out.values():
        v["vs_today"] = round(v["round_ms"] / base, 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--out", default="results/kernel_probe.json")
    args = ap.parse_args()
    if args.cpu_smoke:
        from tests.helpers import tiny_qwen
        model, dev = tiny_qwen(torch.float32, hidden=256, inter=512, vocab=2048), "cpu"
    else:
        assert torch.cuda.is_available(), "run on a Colab T4"
        from bench.run_practice import load_target
        model, _ = load_target("cuda")
        dev = "cuda"
    from dotc.model_ops import RealExecutor
    res = {"gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu (smoke)"}
    t0 = time.time()
    ex = RealExecutor(model, dev)
    res["graphs"] = {k: ex.graph_status.get(k) for k in ("decode", "chunk")} if hasattr(ex, "graph_status") else None
    print("graphs:", res["graphs"], f"({time.time() - t0:.0f} s)", flush=True)

    print("\n=== Part A: where the time goes ===", flush=True)
    res["profile"] = profile_part(ex, model, dev, args.cpu_smoke)
    for label, r in res["profile"].items():
        if label == "decode_ms_by_context":
            print("decode ms by context length:", r)
            continue
        print(f"\n{label}: wall {r.get('wall_ms')} ms, GPU busy {r.get('gpu_busy_ms')} ms, "
              f"GPU idle inside the span {r.get('gpu_idle_inside_span_ms')} ms, {r.get('kernels_per_run')} kernels")
        for k, v in r.get("gpu_ms_by_kind", {}).items():
            print(f"   {k:28s} {v:7.2f} ms")
        for k, v in r.get("top_kernels_ms", [])[:6]:
            print(f"      {v:7.3f} ms  {k}")

    print("\n=== Part B: is a block of a weight matrix bitwise exact? ===", flush=True)
    res["blocking"] = blocking_part(model, dev, n_random=2 if args.cpu_smoke else 12)
    for name, r in res["blocking"].items():
        print(f"{name:22s} {str(r['shape']):16s} {r['mib']:7.2f} MiB  exact block rows {r['exact_block_rows']}  "
              f"NOT exact {r['inexact_block_rows']}")

    if dev == "cuda":
        print("\n=== Part C: GEMV time of a 4-stream decode round ===", flush=True)
        res["l2_interleave"] = timing_part(model, dev, res["blocking"])
        for label, r in res["l2_interleave"].items():
            print(f"{label:36s} {r['round_ms']:8.2f} ms  ({r['vs_today']:.2f}x today)  kernels {r['kernels']}  "
                  f"blocked matrix types {r['blocked_matrix_types']}")
        best = min(res["l2_interleave"].items(), key=lambda kv: kv[1]["round_ms"])
        res["verdict"] = (f"best: {best[0]} at {best[1]['vs_today']:.2f}x today's GEMV time. "
                          + ("Worth building only if <= 0.75x with exact blocks for gate/up/down."
                             if best[1]["vs_today"] > 0.75 else "Promising: send the results back."))
        print("\n" + res["verdict"])
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
