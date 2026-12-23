# Report guide: final facts and the questions each section must answer

The report (`report.pdf`, 3-5 pages) must be **typed by you, in your own words**. This page gives only facts,
numbers, file paths and the questions the judges will look for. It replaces the older top sections of
`docs/report-notes.md` (written before batched decode); the round-by-round history stays there.

Code to submit: GitHub `main` at the frozen engine (836f2e8 or a later docs-only commit). All numbers: Colab T4,
torch 2.12.0+cu126, transformers 5.15.1, Qwen2.5-1.5B @ 8faed761, fp16.

---

## How the 20 report points are awarded (evaluation.md)
| Check | Full credit (5 each) | Your evidence |
|---|---|---|
| Rerunnable submission | Documented public command, from the submitted commit, writes the raw JSON | README "Reproduce": `python bench/run_practice.py --out results/practice.json` |
| Controlled comparison | Baseline, optimized, ablation on both public workloads; ablation changes one named mechanism | `results/practice.json`; ablation = same engine, reference scheduler |
| Measurement to mechanism | A measured difference linked to a counter or trace, and the code responsible | worst-gap contents in the decision trace; counters; `dotc/policy.py`, `dotc/bdecode.py` |
| Limits and interpretation | A real regression, surprise or limit, and its likely cause | cohort-rule regression (P4); ablation catching up; lone-request floor; idle clock drop |

Zero for absent evidence, half for incomplete. **A measured regression with a sound explanation earns full credit.**

---

## 1. Hypothesis
Facts:
- The trade-off: newcomers want their first token soon (Burst, p95 TTFT); running streams want no long pause
  between tokens (Pressure, p95 worst gap). Every prompt chunk you run delays someone's next token.
- The constraint: every token must equal the reference's token (greedy, one request per forward, 128-token chunks).
  So the design keeps each request's arithmetic identical and looks for speed in (a) cheaper execution of the same
  arithmetic and (b) the order of work.
- What we expected at the start (simulator, 12 Dec): Burst ~1.6x, Pressure ~1.3x. What happened: Burst 5.9x,
  Pressure 4.8x on the public pair, mostly from the engine, not the order.

Questions to answer in your words: What did you trade against what? Why did exactness shape the whole design? What
did you expect on each workload, and why was Pressure expected to gain less?

## 2. Design (one full step)
Facts, in the order the code runs (`dotc/engine.py` `Engine.step`, `dotc/policy.py` `TwoClockPolicy.plan`):
1. Stop the idle keep-warm kernel if one is running (`ex.on_step`).
2. Admit waiting requests FIFO up to 8 active (same as the baseline).
3. Free work: prefix copies and identical-prompt copies.
4. Gap clock: one decode for every protected stream. Decodes are collected and run as ONE batched pass.
5. Starvation guard: a junior that waited too long gets a decode; ride-along: juniors join the pass if cheap.
6. TTFT clock: prompt chunks of the oldest request while the budget G = (one protected round) + (one chunk) holds.
7. Slot clock: if requests are queued behind 8 full slots, finish the shortest-remaining request.
8. Juniors within budget. Then flush, emit every token of this step, and if nothing is left, start keep-warm.

Cache ownership: each request owns its transformers `DynamicCache` plus a float32 decode "shadow" of its keys and
values (`dotc/shadow.py`); prefix reuse copies 128-aligned blocks from another request's cache into a new cache in
the same replay only; caches and shadows are released when a request finishes. Nothing survives between replays.

Why the output stays exact:
- Same per-request forwards as the reference (same chunking, same shapes).
- CUDA graphs, merged kernels, head-on-last-16-rows: each checked **bit for bit** against the plain forward at
  start-up, with automatic fallback (`dotc/graphs.py`, `dotc/fused.py`, `dotc/model_ops.py`).
- Batched decode uses our own CUDA kernel that adds the numbers in the same order as cuBLAS, so each row equals its
  single-stream decode (`dotc/gemv_cuda.py`, `dotc/bdecode.py`, checked at start-up).
- Official canary passes through our engine (`tools/check_startup.py`, `results/startup_check*`).

Main files: `submission.py`, `dotc/engine.py`, `dotc/policy.py`, `dotc/model_ops.py`, `dotc/graphs.py`,
`dotc/bdecode.py`, `dotc/gemv_cuda.py`, `dotc/shadow.py`, `dotc/fused.py`, `dotc/keepwarm.py`.

Questions: Walk through one step for a concrete moment (e.g. 4 streams decoding + 1 newcomer). Who owns which cache?
Why can't batching or speculation be used here (they changed 5-9 of 192 outputs)?

## 3. Measurements (public pair, medians of 3, all 18 runs exact)
Final code (Colab step 24 re-run on 23 Dec at 0753f43, keep-warm and cohort fix included; `results/practice_log.txt`).

| | Baseline | Ablation | Optimized |
|---|---|---|---|
| Burst p95 TTFT | 8,287.8 ms | 1,573.1 ms | **1,371.8 ms (6.04x)** |
| Burst makespan | 11,549 ms | 2,346 ms | 2,273 ms |
| Pressure p95 worst gap | 379.6 ms | 90.4 ms | **78.4 ms (4.84x)** |
| Pressure p95 TTFT | 12,070 ms | 2,895 ms | 2,747 ms |
| Pressure makespan | 13,453 ms | 3,555 ms | 3,461 ms |
| Peak MiB burst / pressure | 3,075 / 3,106 | 7,990 / 8,218 | 8,043 / 8,224 |
| Exact fraction (min of 3) | 1.000 | 1.000 | 1.000 |

Points on the public pair: Burst 20 x min(1, 8287.8 / (2 x 1371.8)) = 20; Pressure 20 x min(1, 379.6 / (2 x 78.4))
= 20. Guards pass. Optimized now beats the ablation on every public metric (before the round-25 fix the ablation
was level or slightly ahead on Pressure).
Peak memory is higher because of CUDA-graph buffers and decode shadows (reset after warmup as the brief asks).
Link: `results/practice.json`. Extra evidence beyond the brief: 27 stricter traces (Burst 18.70/20, Pressure
20.00/20) and never-seen random seeds (40.00/40), `results/strict_final_t4*`, `results/random_seed500_t4*`.

## 4. Analysis: one win and one limit (pick one of each)
**Win, with a trace** (recommended): the Pressure worst gap 380 -> 78 ms. `results/practice.json` ->
`decision_trace.pressure.optimized` lists every commit with its reason. Worst gap (trial 1): s1, 80.3 ms, from
553.0 to 633.3 ms. Inside it ran exactly: one 128-token chunk (newcomer p0's last chunk, "TTFT clock: oldest
prefill", which gave p0 its first token at 582.5 ms) and one batched decode pass of 5 rows (the 4 steady streams,
"gap clock: protected stream", plus p0). So gap = one chunk + one pass (~29 + ~51 ms). In the baseline the same gap
holds a chunk plus one separate ~36 ms decode per active stream. Counters (`counters.pressure.optimized`, trial 1):
308 decodes done in 56 batched passes (302 rows), 48 chunks, 512 prompt tokens reused.
Code: gap clock and budget `fits()` in `dotc/policy.py` (`TwoClockPolicy.plan`), the pass in `dotc/bdecode.py`.

**Limit or surprise** (strongest, a real regression with cause):
- Re-measuring the ablation (reference scheduler on our engine) on 14 stricter traces showed it beating our
  scheduler on Pressure (19.98 vs 19.50). Cause: our "cohort rule" (requests arriving together start streaming
  together) was designed when each decode was separate. After batched decode, starting 4 streams together made
  every pass 4-5 rows wide, so every gap = wide pass + chunk (P4: 73.6 ms vs 61.4 ms for the reference order).
  Fix: cohort rule only without batched decode. T4: P4 16.53 -> 19.58 -> 20.00 points
  (`results/strict_ablation_t4*`, `results/strict_r25_t4*`, `results/strict_final_t4*`).
- Other limits you can cite: a request arriving alone cannot reach 2x (about 24 ms of every ~30 ms chunk is the
  exact matrix products, vs the baseline's ~37 ms chunk; B2 1.33x); the T4 drops its clock after ~1 s idle
  (+26-37% on the next first token, `results/keepwarm_probe*`).

Questions: Which number moved, which counter or trace shows why, which line of code made that decision?

## 5. Contributions
- Solo entry (you).
- **AI-assisted coding: declare it** (the code was written with Claude as coding assistant; you directed the work,
  chose between options, ran every T4 experiment and checked the results).
- Reused: PyTorch, Hugging Face transformers (Qwen2 model code), Triton, PyTorch's bundled NVRTC; the brief's driver
  rules re-implemented in `bench/driver.py`.
- **Declare keep-warm explicitly:** an idle-time kernel that holds the GPU clock (`dotc/keepwarm.py`); changes the
  hardware state, not the computation; self-stop 2 s; `DOTC_KEEPWARM=0` disables it. Sparse-trace effect: seed 404
  11.67 -> 17.55 points (`results/keepwarm_check*`).
