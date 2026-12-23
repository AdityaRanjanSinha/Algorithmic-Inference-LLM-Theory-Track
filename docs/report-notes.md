# Report notes (facts to use; the report itself must be in your own words)

The brief says the 3–5 page `report.pdf` must be "written and typed by the team in its own words", and AI-assisted coding must be listed under Contributions. So this file gives you facts, numbers and where to find them, section by section. Write the sentences yourself; the walkthrough (`docs/walkthrough.md`) explains every point.

Fill the **[T4]** items from `results/practice_log.txt` (the table of medians at the end) and `results/practice.json` after the Colab run.

## 1. Hypothesis
- Trade-off: TTFT of newcomers vs gaps of running streams, under the constraint of exact greedy output.
- Constraint drives the design: keep every forward identical to the oracle's (one request, 128-token chunks), so gains must come from scheduling and from not repeating work.
- Expectation (from the simulator): Burst improves a lot (slot freeing + prefill priority + reuse), about 1.6× on the public trace; Pressure improves modestly, about 1.3×, because without batching the work between two steady tokens cannot shrink much.

## 2. Design
- One step, in order: free work → protected decodes → starvation guard → prefill within budget G → slot clock → other decodes. G = protected decode round + one chunk.
- Protected = established before pending newcomers arrived, or arrived no later than an established stream.
- Cache ownership: each request owns a transformers DynamicCache. Reuse copies 128-aligned prefixes from another request's cache into a new cache; identical prompts copy output tokens and adopt the leader's final cache if they need more.
- Exactness argument: same calls, same shapes, caches only grow by concatenation, aligned prefixes only.
- Files: `dotc/policy.py`, `dotc/engine.py`, `dotc/model_ops.py`, `submission.py`.

## 3. Measurements [T4]
For baseline / optimized / ablation on both workloads (medians of 3 runs, from the final table of `bench/run_practice.py`):
- exact-request fraction (min over runs), makespan, Burst p95 TTFT, Pressure p95 TTFT, Pressure p95 worst gap, peak allocated MiB.
- Link `results/practice.json`.
- Simulator predictions to compare against (cost guess 25 ms decode / 45 ms chunk; rerun with your measured costs in notebook step 9):

| Public trace | Baseline | Ablation (baseline policy + reuse) | Optimized |
|---|---|---|---|
| Burst p95 TTFT | 6.14 s | 5.26 s | 3.77 s |
| Burst makespan | 8.65 s | 7.07 s | 7.08 s |
| Pressure p95 worst gap | 233 ms | 233 ms | 176 ms |
| Pressure p95 TTFT | 9.45 s | 9.28 s | 8.29 s |
| Pressure makespan | 10.61 s | 10.43 s | 10.44 s |

### Public pair re-run on the frozen engine (23 Dec, step 24 at 0753f43): this is `results/practice.json`
Burst p95 TTFT 8,287.8 -> **1,371.8 ms (6.04x)**, ablation 1,573.1; Pressure worst gap 379.6 -> **78.4 ms (4.84x)**,
ablation 90.4; Pressure TTFT 12,070 -> 2,747 (ablation 2,895); makespan Burst 11,549 -> 2,273 (2,346), Pressure 13,453
-> 3,461 (3,555); peak 8,043 / 8,224 MiB; all 18 runs exact; keep-warm on (`idle_waits` 1 per run). The table
below (36e5a50) is the earlier run, before the cohort fix and keep-warm.

### Earlier public pair (23 Dec, Colab step 24, GitHub 36e5a50) (file replaced by the re-run above)
Medians of 3 runs, all 18 runs exact (`results/practice_log.txt`). Round-10 files moved to `results/round10/`.

| Public trace | Baseline | Ablation (baseline policy + our engine) | Optimized |
|---|---|---|---|
| exact fraction (min of 3) | 1.000 | 1.000 | 1.000 |
| Burst p95 TTFT | 9,291.9 ms | 1,604.7 ms | **1,572.5 ms (5.91x)** |
| Burst makespan | 12,922 ms | 2,394 ms | 2,441 ms |
| Pressure p95 worst gap | 416.4 ms | 83.6 ms | **87.0 ms (4.79x)** |
| Pressure p95 TTFT | 13,509 ms | 2,975 ms | 3,005 ms |
| Pressure makespan | 15,035 ms | 3,648 ms | 3,758 ms |
| Peak allocated MiB (burst / pressure) | 3,075 / 3,106 | 7,990 / 8,218 | 8,048 / 8,470 |

- Points: Burst 20 x min(1, 9291.9 / (2 x 1572.5)) = 20; Pressure 20 x min(1, 416.4 / (2 x 87.0)) = 20. Guards pass
  (makespan 19-25% of the baseline's, Pressure TTFT 22%). Round 10 was 3.48x / 3.41x.
- Graph check (`results/graph_check_log.txt`): build + self-check 67.7 s; head rows 64/64; merged kernels, decode
  shadow, batched decode on; first-chunk graph, multi-chunk and shadow fill off; 127 partial lengths; public
  requests ALL EXACT. Batched decode: 4 streams 70.3 -> 28.6 ms (2.46x), 8 streams 140.9 -> 46.1 ms (3.06x).
- **Surprise worth reporting:** the ablation is now as fast as the optimized engine on the public pair (round 10:
  ablation 3,432 vs 2,354 ms Burst, 162 vs 116 ms gap). Since rounds 13-15, decoding several streams in one pass
  costs little more than one, so the reference round-robin policy, which decodes every active stream each round,
  no longer pays for its order.

### Rounds 24-25 (23 Dec): where the scheduler still matters, and a rule that batched decoding turned harmful
- **T4, 14 stricter traces, baseline / optimized / ablation** (`results/strict_ablation_t4*`, Colab step 31, all
  exact): Burst 19.53 vs ablation 19.51 of 20, Pressure 19.50 vs ablation **19.98**. Our scheduler is faster in ms
  where admission order matters (p95 TTFT: B12 3,746 vs 4,272 ms; B13 1,393 vs 1,974; B14 159 vs 177; B6 10,957 vs
  11,884), but both reach 20/20 there. The ablation is faster on decode-heavy traces (B7, B10) and on Pressure
  gaps (P7 110 vs 86 ms, P8 84 vs 71, **P4 73.6 vs 61.4 ms = 16.53 vs 19.83 points**).
- **Cause (simulator with the T4's batched-decode table reproduces it: P4 69.2 vs 55.3 ms):** the cohort rule
  (requests arriving together run all their non-final chunks first, so they start streaming together) was
  designed when each stream's decode was a separate forward. With batched decoding, starting all four streams
  together makes every pass 4-5 rows wide, so each gap = a wide pass + a chunk (~58-69 ms). The reference order
  starts them one after another, so passes stay 1-2 rows (~21 ms) + a chunk (~27-33 ms) = ~50-55 ms.
- **Fix (round 25):** the cohort rule now applies only when batched decoding is off (`cohort_bdec=False` in
  `dotc/policy.py`); without batched decoding it still helps (sim P4 9.57 vs 7.78 points, random 19.75 vs 19.15).
  Simulator with the T4 table, 27 strict + 140 random traces per family: Pressure strict 19.69 -> 20.00 (P4 16.28
  -> 20.00), every other trace unchanged, Burst unchanged.
- **T4 confirmation (Colab step 32, `results/strict_r25_t4*`, `results/random_seed400_t4*`, all exact):** P4 worst gap
  73.6 -> **61.2 ms, 16.53 -> 19.58 points** (ablation 19.36 in the same run); 7 Pressure strict traces 19.94/20
  (ablation 19.91). Side effect: P1 (24 long requests at once) 85 -> 143 ms but still 3.0x the baseline (20/20); the
  simulator shows the same direction (80 -> 100 ms) and that the smallest safety margin over 107 Pressure traces
  rises from 1.63x to 2.04x (P4). Never-seen seeds 400-404: Pressure 20.00/20 on all 5, Burst 18.31 (seed 404 = 3
  short requests spread over 2.1 s, 42.5 vs 49.2 ms: the lone-request floor), 38.31/40.
- **Report angle:** a rule that was right for one cost structure became wrong after another optimisation changed
  the costs; found only because the ablation was re-measured on stricter traces.

### Final T4 run without CUDA graphs (commit e1a36cb), medians of 3: results/t4_before_graphs/practice.json
| Public trace | Baseline | Ablation | Optimized |
|---|---|---|---|
| exact fraction (min of 3) | 1.000 | 1.000 | 1.000 |
| Burst p95 TTFT | 8,080 ms | 6,606 ms | 4,469 ms |
| Burst makespan | 11,282 ms | 9,352 ms | 9,433 ms |
| Pressure p95 worst gap | 374.3 ms | 352.7 ms | 294.0 ms |
| Pressure p95 TTFT | 11,863 ms | 11,559 ms | 9,983 ms |
| Pressure makespan | 13,196 ms | 13,318 ms | 13,060 ms |
| Peak allocated MiB (burst / pressure) | 3,075 / 3,106 | 3,157 / 3,372 | 3,156 / 3,371 |
| Engine steps per Burst run | 60 | 58 | 81-94 (was ~3,200 before the fix) |

- Points implied on the public pair: Burst 20 x 8080/(2 x 4469) = 18.1; Pressure 20 x 374.3/(2 x 294.0) = 12.7. All guards pass.
- Calibration: decode 33.9 ms, 128-token chunk 33.4 ms.

### First T4 run, before the idle-step fix (13 Dec 2026, Tesla T4, torch 2.12.0+cu126, transformers 5.15.1), medians of 3
| Public trace | Baseline | Ablation | Optimized |
|---|---|---|---|
| exact fraction (min of 3) | 1.000 | 1.000 | 1.000 |
| Burst p95 TTFT | 7,881 ms | 7,014 ms | 4,901 ms |
| Burst makespan | 11,119 ms | 9,555 ms | 9,657 ms |
| Pressure p95 worst gap | 409.7 ms | 399.0 ms | 297.2 ms |
| Pressure p95 TTFT | 12,107 ms | 11,858 ms | 9,824 ms |
| Pressure makespan | 13,505 ms | 13,256 ms | 13,194 ms |
| Peak allocated MiB (burst / pressure) | 3,075 / 3,106 | 3,157 / 3,372 | 3,156 / 3,370 |

- Points this implies on the public pair: Burst 20 x 7881/(2 x 4901) = 16.1; Pressure 20 x 409.7/(2 x 297.2) = 13.8; all guards pass.
- Calibration: decode 34.5 ms, 128-token chunk 33.7 ms. On the T4 a 128-token chunk costs about the same as a 1-token decode: the forward pass is dominated by CPU/launch overhead, not GPU math.
- That exposed a bug: with decode > chunk, a step whose only work was a "junior" decode never fit the budget, so the engine spun through ~3,200 empty steps on Burst (counter `steps`, vs 81 on Pressure). Fixed in commit after b0b45c4 (a step that has run nothing always runs one decode). Re-run notebook cell 6 to get final numbers from the fixed code.
- Batch probe: no linear layer was bitwise equal between 1 row and a row inside 8 or 128 rows; yet a batched greedy run of 8 public prompts x 24 tokens matched the oracle on all 8. So batching changes the arithmetic (not exact by construction) but flips are rare on this text: a measured risk, which is why we kept one request per forward.
- Baseline worst gap varied 378-428 ms across trials: real T4 timing noise, which the simulator does not model.

### Round 3 T4 run with CUDA graphs (15 Dec, commit ab444c6), medians of 3: results/before_startup_fix/practice.json
Graph self-check on the T4: decode True, chunk True; 6 public requests ALL EXACT (`results/graph_check_log.txt`). Decode 33.89 → 18.82 ms with graphs (1.8× faster); 128-token chunk 33.36 → 30.26 ms. Engine calibration during the run: decode 21.1 ms, chunk 33.5 ms. All 18 runs exact. Baseline runs without graphs (it is the reference engine); ablation and optimized both use graphs, so ablation vs optimized isolates the two-clock scheduler.

| Public trace | Baseline | Ablation | Optimized |
|---|---|---|---|
| Burst p95 TTFT | 8588 ms | 4180 ms | 2526 ms |
| Burst makespan | 11982 ms | 5679 ms | 5599 ms |
| Pressure p95 worst gap | 419.5 ms | 196.4 ms | 147.4 ms |
| Pressure p95 TTFT | 12514 ms | 7648 ms | 6277 ms |
| Pressure makespan | 14027 ms | 8664 ms | 8524 ms |
| Peak allocated | 3174–3204 MiB | 3242–3448 MiB | 3242–3448 MiB |

- Points (20 × min(1, B/(2T))): Burst 8588/2526 = 3.4× → 20/20; Pressure gap 419.5/147.4 = 2.85× → 20/20. Guards pass (makespan and Pressure TTFT both below baseline). So 40/40 latency points on the public pair, plus exactness.
- Hidden traces: simulator with the measured graph costs, same costs for all variants so it shows the scheduler alone (`results/simulation_t4_graphs.txt`): optimized 27.1/40 vs ablation 21.9 on 120 random traces. The real score on hidden traces should be higher than that, because the real baseline has no graphs.
- Batch probe repeated: still no linear layer bitwise equal across batch sizes; batched greedy differed on 0 of 8 requests.

### Round 3 (15 Dec): CUDA graphs, less overhead, re-tuning
- Why: the T4 calibration showed decode (33.9 ms) ≈ 128-token chunk (33.4 ms), so the forward is CPU/launch-bound, not GPU-bound. Removing launch overhead is the biggest lever left that keeps the arithmetic identical.
- Design: the forward is cut at attention. Graph segments: (embed + rotary + layer-0 pre-attention), then (post-attention of layer i−1 + pre-attention of layer i) for each layer, then (post-attention + final norm + lm_head + argmax): 29 graphs per shape, two shapes (1 token, 128 tokens). Attention itself runs eagerly with transformers' own attention function on the normal DynamicCache, so cache lengths, strides and SDPA kernel choice are exactly the plain path's.
- Safety: at start-up a self-check compares logits and caches bit for bit with plain transformers (prompts of 128, 256 and 300 tokens, chunk by chunk, plus 4 decodes each). Graphs are used only for the shapes that pass. CPU tests: segmented forward = transformers bitwise (fp32, bf16); a test plants a difference and checks the self-check catches it; stress run 1,932/1,932 request outputs exact including the graph path.
- Rejected: a preallocated (static) KV cache. Attention over a slice of a big buffer has different strides and can make PyTorch pick a different SDPA kernel, i.e. different rounding. The remaining scheduler Python is ~15 µs per step, negligible next to 33 ms.
- Re-tuning (`bench/tune.py`, 36 settings × 3 cost models: T4 eager measured, and two guesses for graph costs): the only change worth making was `junior_alone_factor` 1.0 → 1.5 (mean over 120 random traces 26.16 → 26.57 points, worst model 25.70 → 26.27, public pair 30.95 → 32.06).
- Fill from the new run: `results/graph_check_log.txt` (self-check status, decode/chunk ms with and without graphs, ALL EXACT), the new `results/practice.json` (its `environment.cuda_graphs`), and the medians table.

### Hidden-trace rehearsal on the T4 (15 Dec, results/before_startup_fix/random_t4.json)
- 10 random Burst + 10 random Pressure traces, held-out seeds 100-109, 3 runs each, random token ids: all exact. Mean 17.90/20 Burst + 16.67/20 Pressure = 34.57/40 latency points. Simulator with the measured costs predicted 18.06 and 14.38.
- Short of 2x: Burst with 1 request or sparse arrivals (nothing to schedule; TTFT = prefill time). Pressure where all 5 requests arrive together at t=0 (worst gap 155-220 ms in the start-up phase, when streams that already have a token wait behind two chunks of other streams).

### Round 4 (15 Dec): fix for the start-up gap
- Cause (simulator reproduces it): when all requests arrive together, nobody is "established", so the first stream to get a token is a junior and waits while the others prefill (two chunks plus decodes between its tokens).
- Fix: requests that arrive within 50 ms of each other are a cohort; their non-final chunks run before any final chunk, so they start streaming together. Also junior_factor 6 -> 3 (`bench/tune_graphs.py`, baseline at eager costs, optimized at graph costs).
- Simulator: tuning seeds 35.43 -> 36.12 of 40; held-out seeds 100-159: 36.19; the same 10+10 traces as the T4 rehearsal: 32.85 -> 33.99 (all from Pressure). Public pair stays 40/40. Remaining Pressure gap is about one decode round of all 5 streams plus a chunk: without batching, decode cost sets this floor.
- T4 result (commit 0712761): random traces 34.57 -> **36.64/40** (Burst 17.90 -> 18.50, Pressure 16.67 -> 18.14), all exact; seed 101 Pressure 10.3 -> 16.5. Public pair still 40/40, all 18 runs exact: Burst p95 TTFT 8337 -> 2722 ms (3.06x), Pressure worst gap 410.9 -> 144.8 ms (2.84x). These are now results/practice.json and results/random_t4.json; the round-3 versions are in results/before_startup_fix/.
- Tried and rejected: treating simultaneous arrivals as protected peers (lower score; it delays Burst TTFT).

### Exactness probe at scale (15 Dec, results/exactness_probe.json)
- 192 prompts (organiser-style records, Qwen-sampled natural text, random tokens) x 64 output tokens = 12,288 positions vs the oracle, on the T4.
- Flipped prompts: batch2 9/192, batch4 9/192, batch8 7/192, speculative verify with a perfect draft (5 tokens per pass) 5/192, prompt-lookup speculative 8/192. Every group (records, sampled, random) had flips.
- Every flip happened where the oracle's top-2 logit margin was 0.0156 or less (one or two FP16 rounding steps), 0 in about half of them (an exact tie, broken by lowest id). 142 of 12,288 positions have margin < 0.05, 22 are exact ties: near ties are common enough to hit.
- What it would have bought: a batched step of 8 costs 34.0 ms vs 34.5 ms for one decode; prompt-lookup gives 2.44 tokens per pass. Large speed-ups, but about 4% of 64-token requests change output, so roughly a third of 12-request traces would contain a flip (losing that trace's latency points and exactness). Expected loss far exceeds the at most +3.4 points left to gain. Decision: keep one request per forward, single-token decode.

### Round 5 (15 Dec): CPU/GPU overlap, measured and rejected
- Pipelined token readback (queue the next forward before reading the previous token; vLLM async output processing, SGLang/TensorRT-LLM overlap schedulers). Exact on the T4 (ALL EXACT), but decode 19.31 -> 18.90 ms only: after graphs the decode is GPU-bound. Random traces 36.41 vs 36.64 (no gain); Pressure gaps slightly worse from commit jitter. Off by default. Details: docs/research-what-is-left.md, results/pipeline_experiment/.

### Round 6 (18 Dec): seniority tiers (T4 confirmed, commit 1340286)
- Only streams that arrived within 50 ms of the oldest decoding stream are protected; later arrivals decode in the leftover budget (starvation guard still applies). Uses observed arrival times only.
- Simulator at measured T4 costs: 36.19 -> 37.74/40 on held-out seeds 100-159 (Pressure 17.12 -> 18.48), similar on two other seed sets, no guard failures, public 40/40.
- T4: random traces 36.64 -> **37.59/40** (Burst 18.64, Pressure 18.95), all exact; public pair 40/40 (Burst p95 TTFT 8552 -> 2772 ms, Pressure worst gap 397.8 -> 140.8 ms), 18/18 runs exact. Previous results in results/before_tiers/.
- Partial-chunk graph probe (results/partial_chunk_probe_log.txt): exact at n = 1, 7, 33, 64, 100, 127; plain 34-46 ms vs graph 18-31 ms; capture ~0.1 s and 17-88 MiB per length.
- Worst-gap floor argument for the remaining Pressure traces: >= one chunk + 4 decodes (about 121 ms). See docs/research-what-is-left.md.

### Round 7 (18 Dec): graphs for partial prefill chunks (T4 confirmed, commit 4754871)
- Every prompt whose length is not a multiple of 128 ends with a shorter chunk, which ran on the plain (launch-bound) path: 34-46 ms on the T4 vs 18-31 ms as a graph (probe). Now graphs are captured for all lengths 1-127 during warmup, sharing one memory pool (graphs are replayed one at a time, so their temporaries can share memory), each kept only if a bitwise check against transformers passes (empty cache and after a 128-token chunk). Memory budget 3 GB; DOTC_PARTIAL=0 turns it off.
- T4: self-check passed for lengths 1-98 (budget reached at 98; about 30 MiB per length even with a shared pool; build 28 s in warmup). Random traces 37.59 -> **37.84/40** (Burst 18.64 -> 19.00, Pressure 18.85), all exact; the 1-request burst went 9.4 -> 15.9 points (TTFT 45.7 -> 25.9 ms). Public pair 40/40 (Burst 7603 -> 2815 ms, Pressure gap 382.7 -> 136.7 ms), 18/18 exact. Budget then raised to 4.6 GB to cover all 127 lengths.
- Note for the report: peak allocated MiB now includes the graphs' memory pool (~3 GB) for every variant run in the same process, baseline included (6.2-6.5 GB vs 3.2-3.4 GB before).
- CPU tests: segmented partial forwards equal transformers bitwise for n = 1, 5, 72, 127 (fp32, bf16); engine with partial segments matches the oracle.

### Round 8 (18 Dec, evening): budget fix, skipped output head, cleaner evidence (T4 confirmed, commit 72bc3c7)
- **Gap-budget fix** (`dotc/policy.py`, `fits`, `own_decode`). The T4 decision trace showed the public Pressure worst gap (140 ms) contained one decode too many: s0 decoded twice (gap clock, then slot clock) plus a chunk, i.e. c + 5d. Cause: the budget check left out the waiting stream's own next decode. Simulator: +0.3 to +0.7 of 40 on three held-out seed sets, Pressure only, no guard failures. This is a good "measurement to mechanism" story: a trace showed the extra decode, the code line explains it, the fix removes it.
- **Output head skipped on chunks inside a prompt** (`dotc/graphs.py` `run(logits=False)` / `finish`, `dotc/model_ops.py` `LazyToken`, `dotc/engine.py` `final=`). Only the last chunk's token is needed; the skipped segment writes no KV, so outputs cannot change. Its inputs are kept, so if a later request's whole prompt equals that prefix, the token is computed from them, bit-identically. Counter: `materialized_tokens`; timing kind `chunk_nf`. T4: a 128-token inner chunk takes 28.97 ms without the head vs 34.13 ms with it (medians in `practice.json` `calibration`), about 5.1 ms or 15% saved; `materialized_tokens` was 2 on the public Burst trace, so the stashed path ran on the GPU and stayed exact.
- **Cost estimates seeded at warmup** (`calibrate` in `dotc/model_ops.py`): recorded in `environment.cuda_graphs.calibration_ms`.
- **Evidence changes in practice.json:** baseline now runs before the graphs are built, so its `peak_allocated_mib` is clean again (it was 6.2-6.5 GB only because the graph pool was already allocated); `decision_trace.<family>.<variant>` now exists for trial 1 of every variant (was optimized only); `calibration.chunk128_no_head_ms_median`.
- **T4 results (round 8 code):**
  - Random rehearsal (20 held-out traces, `results/random_t4.json`): 37.84 -> **38.67/40** (Burst 19.00 -> 19.27, Pressure 18.85 -> 19.40; the simulator had predicted 19.10 / 18.62), every run exact, 16 of 20 traces at full points. Short of full points: Burst 100 (5 sparse requests, 1.63x) and 104 (1 request, 1.64x); Pressure 101 (1.63x) and 107 (1.78x), both 4 steady streams + 1 newcomer. Pressure 107 went 148.5 -> 115.0 ms. Older results: `results/before_round8/`.
  - Public pair (`results/practice.json`, medians of 3, all 18 runs exact): Burst p95 TTFT 8564.1 -> 2760.3 ms (3.10x; ablation 4060.3 ms); Pressure p95 worst gap 425.3 -> 130.5 ms (3.26x; ablation 186.1 ms); Pressure p95 TTFT 12403.8 -> 5784.7 ms; makespan Burst 11908 -> 5547 ms, Pressure 13834 -> 8115 ms. 40/40.
  - Peak allocated memory: baseline 3075 / 3106 MiB (clean again), optimized 7917 / 8157 MiB. The ~5 GB difference is the graphs (memory pool for the 124 partial-chunk lengths, 4655 MiB, built in 37.5 s).
  - Graph check (`results/graph_check_log.txt`): decode 44.34 -> 19.07 ms, chunk 45.27 -> 31.29 ms. The run stopped at the public-trace check because `public-inputs.json` did not exist yet (step 4 is optional now); fixed: every script tokenises the inputs itself if the file is missing. Budget raised to 4.8 GB so all 127 lengths fit.
  - What is left inside the worst public Pressure gap (131 ms): it is the start-up gap. Stream s0's gap between its 1st and 2nd token holds the final prefill chunks of s1, s2 and s3 plus s0's own decode (3c + d). Protecting the peers' prefill would move that cost to Burst TTFT (tried and rejected in round 4).
- **Step 5b again (after the fix, `results/graph_check_log.txt`):** all 127 partial lengths built (4869 MiB, 36.5 s), public traces ALL EXACT; decode 34.38 -> 18.73 ms, chunk 33.32 -> 30.07 ms, inner chunk without the head 29.33 ms (calibration: 31.08 vs 26.14 ms). The round-8 practice and random numbers were measured with 124 lengths; the round-9 run (below) used all 127 and is the one to report.
- **Idle probe (`results/idle_probe.json`), a limit to report:** after 1 s or more with no GPU work, the T4 lowers its clock (SM 1455 -> 585 MHz). The first 59-token prefill then takes 36.8 ms instead of 26.7 ms (+38%), and the 3 decodes after it 25.4 instead of 18.7 ms; after 0.2 s idle there is no penalty. A light keep-alive (one tiny kernel every 5 ms) did not help. It costs nothing in our rehearsal: Burst 104's single request measured 25.8 ms, the warm value, because our harness runs replays back to back; in Burst 100 the request that follows 1.8 s of idle has a 39 ms first token (simulator), while the slowest one (333 ms on the T4, 346 ms in the simulator) is the second request, whose prefill shares the GPU with the first request's decodes. If the judges' harness pauses for more than 1 s before a timed run, a tiny trace would start on a cold GPU.
- **Two T4 probes closed two open questions:**
  - Oracle style (`results/oracle_style_probe.json`): on 1000 prompts, computing the output head on the last row only (`logits_to_keep=1`, as `generate()` does) changes the bits of the last row's logits for 997 prompts but the first token for **0** (61 near ties below 0.0625 margin). `generate(prefill_chunk_size=128)` matched our engine on all 60 prompts tried. So the judge's oracle style cannot cost exactness on prompts like these.
  - Two CUDA streams (`results/concurrency_probe*.json`): running a newcomer's chunk beside the decodes is exact in every flavour but shortens a round by only 2.1% (equal priority; 0.3% in the second run; high priority and a helper thread were slower). Needed: >= 15%. **Rejected.** A 128-row GEMM is already close to the T4's compute limit, so the two jobs mostly compete for the same units. Green contexts are not available on this PyTorch build ("only supported on CUDA 12.8+", the wheel is cu126).
- **Figures:** `python tools/make_figures.py` writes `results/figures/`: `pressure_gaps.png` (every steady gap, three variants), `burst_ttft.png` (TTFT per request, p95 lines), `decision_strip.png` (what ran inside the worst gap), `random_points.png` (points per held-out trace).

### Round 9 (18-20 Dec): where the time goes, and merged kernels (T4 confirmed, commit 65ba389)
- **Profile of one decode on the T4** (`results/kernel_probe_log.txt`, `tools/probe_kernels.py`): 20.9 ms = ~13.7 ms reading the weights (about 95% of the T4's real memory speed) + ~4.3 ms in ~1,300 tiny elementwise kernels + ~1 ms attention + ~1 ms idle. Good "measurement to mechanism" material: it explains why one-at-a-time decoding has a hard floor and where the remaining overhead sits.
- **Rejected with numbers:** sharing weight blocks between streams through the 4 MiB L2 cache (only blocks too big for the cache keep the bits); waiting for a steady stream to finish before prefilling a newcomer (loses points even if the engine knew the guard limit); protecting already-started peers at start-up (noise). See docs/research-what-is-left.md "Third pass".
- **Built:** merged elementwise kernels (`dotc/fused.py`) that repeat PyTorch's arithmetic step for step (float32 math, half rounding at the same points, no fused multiply-add, the same `expf`); checked bit for bit at build (all 65,536 half inputs for SiLU, then real layer inputs, then the whole forward), automatic fallback to the unmerged graphs. `DOTC_FUSED=0` turns them off.
- **T4 results (20 Dec, round 9 code = the code to submit; 127 partial lengths, merged kernels on):**
  - Graph check (`results/graph_check_log.txt`): `'fused': True, 'fused_note': 'ok'`, public traces ALL EXACT. Merged ON vs OFF on the same graphs, alternating, context ~520-580: decode 19.65 vs 21.09 ms (-1.44 ms, -7%), 128-token chunk 27.18 vs 29.62 ms (-2.44 ms, -8%), inner chunk without the head 25.07 vs 27.77 ms (-2.70 ms, -10%). This ON/OFF pair is the clean measurement of the merged kernels alone.
  - Random rehearsal (same 20 held-out traces, `results/random_t4.json`): 38.67 -> **39.62/40** (Burst 19.27 -> 19.82, Pressure 19.40 -> 19.80; simulator 19.52 / 19.28), every run exact, 17 of 20 traces at full points. Short of full points: Burst 104 (1 request, 1.82x, 18.21 pts), Pressure 101 (1.87x, 18.68) and 107 (1.93x, 19.33), both 4 steady streams + 1 newcomer; their worst gap is still one newcomer chunk + 4 decodes (~103-108 ms; full points need about 100 ms). Part of the rise is run-to-run noise in the baseline (Burst 100: baseline 541.8 -> 630.4 ms); recomputed with the round-8 baselines the total is about 39.5. Older results: `results/before_round9/`.
  - Public pair (`results/practice.json`, medians of 3, all 18 runs exact): Burst p95 TTFT 8788.9 -> **2474.8 ms (3.55x)**, ablation 3655.3 ms; Pressure p95 worst gap 395.3 -> **115.8 ms (3.41x)**, ablation 169.8 ms; Pressure p95 TTFT 12734.3 -> 5208.2 ms (ablation 6427.9); makespan Burst 12227 -> 5015 ms (ablation 5017), Pressure 14340 -> 7366 ms (ablation 7335). 40/40.
  - Per-forward times in the same run (`calibration`): decode 20.60 -> 18.55 ms, 128-token chunk 34.13 -> 29.90 ms, inner chunk 28.97 -> 25.45 ms (round 8 -> round 9; includes machine-to-machine variation, so quote the ON/OFF pair above for the merged kernels' own effect).
  - Peak allocated memory: baseline 3075 / 3106 MiB, optimized 8131 / 8371 MiB (graph pool 4869 MiB for 127 partial lengths, built in ~39 s).
  - These practice and random numbers come from the final code, so the report's table can use them as they are.
- **Safety:** the partial-chunk graph budget now leaves 1.5 GB of the GPU free for the timed runs on any machine.

### Round 10 (20 Dec): decode attention without re-converting the whole cache (T4 confirmed, GitHub commit 957f090)
- **Finding (from PyTorch's source, v2.12.0 `attention.cpp` and `sdp_utils.cpp`, matched to the round-9 profile):** for a decode, transformers asks PyTorch for grouped-query attention (12 query heads, 2 key/value heads). On a T4 neither fused kernel accepts that (flash attention needs sm80+, the memory-efficient kernel needs equal head counts), so PyTorch runs its "math" fallback: convert the whole cache to float32, repeat the 2 heads to 12, multiply the keys by the scale, then two matrix products and a softmax. The first three steps touch every cached token again at every step (~29 KB per token per layer). That is why a decode grew by 5.5 us per token of context (19.3 / 21.0 / 22.3 ms at 300 / 600 / 830 tokens), and the float32 kernels in the profile (0.98 ms scale multiply, 0.91 ms float32 matrix-vector products at context 600) are this path.
- **Built:** `dotc/shadow.py`. Those three steps are element by element, so an old token's float32 values never change. Each request keeps them in a float32 "shadow" (344 KB per token) and adds one row per step; the matrix products and softmax run on the same numbers with the same PyTorch calls and layout. `_safe_softmax` equals plain softmax here because a decode has no mask (no score is -inf). Checked at start-up against the plain transformers decode (contexts 1-700, 32 steps each, including a re-allocation); falls back by itself; freed when its request finishes; budget = free memory minus 1.5 GB, at most 4 GB.
- **CPU tests:** bit-identical to PyTorch's math attention in float32 and float16, end-to-end engine exact, shadows freed, a too-small budget falls back with the same tokens, and a negative control (scale off by one part in a million) is caught.
- **Simulator (round-9 T4 costs, decode slope 5.5 -> 1.8 us per token):** held-out seeds 100-109: 39.49 -> 39.73 of 40 (Pressure 19.68 -> 19.92; the single-newcomer traces gain because their steady streams have ~500-token contexts); seed sets 0-59 and 200-259: +0.03 (already near full points). Burst 104 (one 59-token request) is unchanged.
- **T4 results (20 Dec, final code):**
  - Graph check (`results/graph_check_log.txt`): `'shadow': True, 'shadow_note': 'ok'` (budget 2786 MiB), merged kernels on, 127 partial lengths, public traces ALL EXACT. Shadow ON vs OFF, same decode graph, alternating: **17.05 vs 17.95 ms at ~128 tokens, 17.71 vs 19.68 ms at ~512, 18.61 vs 22.40 ms at ~1024**: the saving grows by ~3.7 us per token of context, as the memory-traffic estimate predicted (3.7 us). Counters: 12 shadows created, 1 grown, 0 refused. (In this run the "merged kernels ON/OFF" decode line also had the shadow on the ON side; use round 9's 19.65 vs 21.09 ms for the merged kernels alone. Fixed in `tools/check_graphs.py` for later runs.)
  - Random rehearsal (same 20 held-out traces, `results/random_t4.json`): **39.50/40** (Burst 19.71, Pressure 19.79), every run exact, 17 of 20 at full points. Our times improved on 17 of 20 traces, but the baseline, measured again in each run, varied a lot (Pressure 109: 302 ms in round 9, 216 ms now; Burst 104: 43.5 vs 41.3 ms), so the raw total moved down 0.12. Scored against the average of the three baseline runs (round 8, 9 and 10; the baseline code never changed): round 8 38.80, round 9 39.55, **round 10 39.66**. Short of full points: Burst 104 (one 59-token request, 24.2 ms), Pressure 101 (worst gap is now the start-up gap, 3 chunks + 1 decode, ~105 ms vs ~98 needed), Pressure 109 (baseline 216 ms this run).
  - Public pair (`results/round10/practice.json`, medians of 3, all 18 runs exact): Burst p95 TTFT 8187.4 -> **2353.7 ms (3.48x)**, ablation 3431.7 ms; Pressure p95 worst gap 394.3 -> **115.5 ms (3.41x)**, ablation 162.1 ms; Pressure p95 TTFT 12083.5 -> 5015.7 ms (ablation 6089.3); makespan Burst 11431 -> 4759 ms (ablation 4734), Pressure 13444 -> 6892 ms (ablation 6932). 40/40. Calibration medians: decode 17.83 ms, chunk 30.90 ms, inner chunk 25.99 ms.
  - Peak allocated memory: baseline 3075 / 3106 MiB; optimized 9508 / 10707 MiB; ablation 9457 / 9684 MiB (graph pool 4869 MiB + decode shadows; the T4 has 15 GB). Older results: `results/before_round10/`.

### Rounds 11-18 (20-22 Dec): stricter traces, batched decoding, and the exact order of cuBLAS's products
Full details and every number: `docs/research-what-is-left.md` (sections "Round 11" to "Round 18 on the T4").
- **Stricter test set (round 11):** `bench/strict.py` = 27 hand-built edge traces (lone long prompts, 24 x 768 maximum
  load, many identical prompts, steady streams with long outputs). `bench/run_strict.py` runs them on the T4.
  First T4 run: Burst 15.73/20, Pressure 18.12/20, all exact; the simulator was within ~0.3 points per family.
- **Several prompt chunks in one forward (round 12, `dotc/multi.py`):** exact on the T4 but slower, so the start-up
  check turns it off by itself (6 chunks in one pass 206 ms vs 6 x 26 ms): cuBLAS changes kernels with the row count.
- **Several streams' decodes in one pass (rounds 13-15, `dotc/bdecode.py`, `dotc/gemv_cuda.py`):** the obstacle to
  batching was that cuBLAS's one-row product (gemv) adds in a different order than a many-row product. Recovered
  cuBLAS's adding order on the T4 with order-revealing inputs (`tools/probe_gemv_order.py`, `tools/gemv_family.py`,
  `dotc/gemv_params.json`), then wrote a CUDA kernel that adds in exactly that order for several rows at once
  (bit-exact for every shape and 1-8 rows, checked at start-up; it falls back by itself). Round 15 moved attention's
  small per-stream steps inside the CUDA graphs. One pass for 2 / 4 / 8 streams: 21.5 / 28.6 / 44.4 ms vs 17.4 ms
  for one stream (`results/graph_check_r15_log.txt`, `results/bdecode_profile*`). Strict Pressure 18.12 -> 19.69
  (P4, steady streams with 12 long outputs: 0.95x -> 1.75x), all exact.
- **Overfitting check:** seeds 200-209 were never used for tuning. Prediction written before the run: Burst ~18.7,
  Pressure ~20.0; T4: **38.63/40 (Burst 18.63, Pressure 20.00)**, all exact (`results/random_seed200_t4*`). Tuning
  seeds 100-109 with round 15: 39.83/40 (`results/random_r15_t4*`). Strict with round 15: Burst 16.04, Pressure
  19.69 (`results/strict_r15_t4*`).
- **cuBLAS's prompt-chunk order (rounds 16-18, `dotc/tc_gemm.py`, `dotc/tc_fast.py`, `dotc/tc_prefill.py`):** our
  own tensor-core kernels reproduce cuBLAS's 128-row products bit for bit for q, o, gate, up, down and the output
  head, for any number of rows: cuBLAS splits long sums into slices (q/o 2 x 768, down 5 x 1792), rounds each to
  fp16 and adds them in order (`results/splitk_probe*`, `results/tc_prefill_tune*`). k/v (12-slice reduce) not
  matched. **Limit found:** inside a CUDA graph, even cuBLAS over 6 chunks at once is only 1.21x faster than chunk
  by chunk, and our kernel reaches 0.73x of cuBLAS, so it is not used. A lone long prompt's first token is bound
  by 128-row products that already run near cuBLAS's best (B2/B4/B11 stay at ~1.1-1.6x).
- **Code to submit:** current `main`. Final public-pair numbers for this code: see "Final public pair" below.

### Rounds 19-21 (22-23 Dec): start-up limits, official canary, and the lone-prompt floor
Details: `docs/research-what-is-left.md` (sections "Round 19" to "Round 21 on the T4").
- **Host rules (22 Dec):** setup 300 s, engine initialisation 120 s, warmup 90 s, fresh worker per trace. Our start-up
  was reordered so the optional partial-chunk graphs come last and stop at 75 s; T4: initialisation 63-72 s
  (`results/startup_check*`).
- **Official Qwen canary:** PASS on the T4, through both the plain oracle and our engine ([16, 13, 220, 16];
  `tests/official-qwen-canary.json`, `tools/check_startup.py`).
- **Kept:** output head on the last 16 rows only, where cuBLAS gives the same bits (checked for each of the 64
  lengths 65-128 at start-up; last chunk 29.8 vs 33.0 ms); pass-time learning clamped so one slow pass cannot mislead
  the scheduler (strict P4 1.11x -> 1.70x).
- **Tried, exact, no gain, switched off:** prompt-chunk attention on the float32 shadow (failed its own start-up bit
  check: later chunks use PyTorch's memory-efficient kernel, not the math path; the check switched it off by itself);
  first chunk as one graph; filling the decode shadow during the prompt (both 0 ms on the T4,
  `results/round20_probe*`).
- **Limit, measured three ways:** a lone 768-token prompt costs ~160 ms to its first token on the T4 whatever the
  arrangement: merging rows at most 1.21x and inexact (round 18), several chunks of the prompt running at once on
  separate CUDA streams, every kernel unchanged and exact, 0.96-1.03x (round 21, `results/wavefront_probe*`), decode
  beside a chunk 2.1% (round 8). So lone long prompts stay at ~1.3-1.5x of the baseline (13-15 of 20).
- **Never-seen random traces, seeds 300-304:** 40.00/40, all exact (`results/random_seed300_t4*`).

### Rounds 22-23 (23 Dec): short last chunks, GPU clock keep-warm, early first token
Details: `docs/research-what-is-left.md` (sections "Round 22" to "Round 23 on the T4"). All measurement only.
- **Short last chunks:** 17-64 rows cost ~2.5 ms more per forward than 16 because cuBLAS switches to an in-kernel
  sliced kernel; an own exact kernel would win too little (`results/partial_cost_probe*`).
- **GPU clock keep-warm works as a mechanism:** with nothing running, the T4 clock falls to 585 MHz after ~1-2 s idle
  and the next first token is 26-37% slower (59 tokens 33.2 vs 24.2 ms; 768 tokens 208 vs 161 ms). One sleeping
  32-thread block left polling a pinned-memory flag during the gap keeps 1590 MHz (59 tokens 24.2 ms after 5 s;
  768 tokens 164 ms), stops in 0.2 ms, and draws ~50 W instead of ~34 W. Busy spinners heat the card (up to 82 C)
  and make long prompts slower than the sleeping one (`results/keepwarm_probe*`). Not built: the public traces have
  no idle gap over 240 ms, so it would only matter for a pause the judge makes before the clock starts, and it is
  a hardware-state trick the baseline does not get.
- **Early first token, safe but not faster:** a whole-prompt pass changed no first token in 300 prompts (largest
  logit difference 0.059; benchmark-like text prompts have a median top-1 margin of 9.5, so a margin > 1 gate would
  pass 94% with 17x safety). But without CUDA graphs that pass is slower than our graphed chunks (768 tokens:
  258 vs 188 ms), so there is nothing to gain (`results/early_token_probe*`).

### Round 26 (23 Dec): GPU clock keep-warm in the engine (declared; T4 confirmed, GitHub 6ea35c2)
- **What and why:** after ~1 s without work the T4 drops its clock to 585 MHz and the next first token is 26-37%
  slower (round 23). When a step leaves no work (the driver waits for the next release) the engine launches one
  32-thread kernel that sleeps 2 us at a time and polls a pinned-memory flag; the next step flips the flag and it
  returns. It changes the GPU's clock state, never the computation. Safeguards: self-stop after 2 s, stopped by
  every new engine, a dropped engine and process exit; `DOTC_KEEPWARM=0` turns it off; baseline never uses it,
  ablation does (shared engine), so optimized vs ablation still differs only in the scheduler (`dotc/keepwarm.py`).
- **T4 (Colab step 33, all exact):** canary PASS, initialisation 65.1 s of 120 (`results/startup_check*`).
  Five sparse Burst traces, ON vs OFF vs baseline (`results/keepwarm_check*`): seed 404 (3 requests over 2.1 s)
  28.0 vs 42.1 ms = 17.55 vs 11.67 points; S1 (1.5-2.5 s apart) 187 vs 207 ms = 14.35 vs 12.98; S2 (every 1.2 s)
  39.0 vs 42.2 ms = 14.59 vs 13.48; B4/B5 (0.7 / 0.4 s apart, below the ~1 s drop) unchanged. Mean 14.13 -> 15.84.
  Never-seen seeds 400-404 again: **40.00/40** (was 38.31 in step 32; seed 404 11.57 -> 20.00)
  (`results/random_seed400_kw_t4*`).
- **Safety measured:** after a replay's last step a full GPU sync waited exactly 2,000 ms (the self-stop); after
  `stop_all()` 0.48 ms. Remaining exposure to declare: up to 2 s of one sleeping block after our last step.
- **Not changed:** lone long prompts arriving back to back (B2: no idle gap) stay at their floor.

### Final sweep on the final code (23 Dec, Colab step 34, GitHub 7bf3a12): engine frozen
All 27 stricter traces (`results/strict_final_t4*`) and never-seen seeds 500-504 (`results/random_seed500_t4*`),
every run exact. Strict: **Burst 18.70/20** over 15 traces, **Pressure 20.00/20** over 12 (in step 20 / round 15:
B 16.27, P 18.86). Seeds 500-504: **40.00/40**. Below 20: B2 13.33 (one 768-token request alone, 1.33x), B11 13.30
(the same plus a short newcomer later), B5 16.12 (isolated 33-300-token requests), B4 18.27, B15 19.44: all lone
requests, at the floor of about 24 ms of exact cuBLAS products per 128-token chunk vs the baseline's ~37 ms chunk.
Smallest margins above full marks: P4 2.07x, B1 2.27x, B14 2.46x, B3 2.55x. Peak memory 6.5-9.8 GB.

## Evidence map: which file answers which report check
| Rubric check (5 pts each) | What to show | Where |
|---|---|---|
| Rerunnable submission | The one command and what it writes | README "Reproduce"; `python bench/run_practice.py --out results/practice.json` |
| Controlled comparison | Baseline / optimized / ablation on both workloads; ablation = same engine, reuse and graphs, only the scheduler swapped for the reference one | `results/practice.json` `summary`; `submission.py` (variant switch) |
| Measurement to mechanism | One measured difference + the trace/counter + the code line | `decision_strip.png` and `decision_trace.pressure.optimized` around the worst gap; `dotc/policy.py` `fits`; or Burst `slot clock` commits + `admit` events vs the ablation's trace |
| Limits and interpretation | A real limit or regression and its cause | Lone long prompt ~160 ms whatever the arrangement (rounds 18 and 21, `results/wavefront_probe*`); P4 regression from a learned pass cost and its fix (`results/strict_r19_t4*` vs `strict_r20_t4*`); Pressure floors: one chunk + 4 decodes, and the start-up gap 3 chunks + 1 decode (single-newcomer traces at 1.87x); start-up gap 3c + d; GPU clock drop after 1 s idle (+38% on the first prefill, `results/idle_probe.json`; addressed by keep-warm, round 26, declared); memory (peak 9.5-10.7 GB vs 3.1 GB: graph pool + decode shadows); pipelined readback and two CUDA streams measured and rejected (`results/concurrency_probe.json`, 2.1%); batching / speculation flip 5-9 of 192 prompts (`results/exactness_probe.json`) |

## 4. Analysis (pick one win and one limit)
- **Win, with a counter:** the decision trace in `results/practice.json` (`decision_trace.burst.optimized`; older files: `decision_trace.burst`) has a reason on each commit. Count `slot clock` decodes and look at when queued requests get `admit`ted. Compare with the baseline, where the first slot frees only after round-robin decoding of all 8. Also `counters`: chunks and decodes computed vs copied (`reused_prompt_tokens`, `copied_tokens`).
- **Limit or surprise (choose):**
  - Pressure gain is capped without batching (explain why: work between two steady tokens).
  - Interaction: prefix reuse made the public Pressure gap worse in one version (204 vs 179 ms) until the guard/budget fix; explain with the trace.
  - Two starvation bugs found on random traces (204 ms and 1,755 ms gaps) and their fixes.
  - CPU kernels were batch-invariant, so CPU tests cannot settle the batching question; T4 probe result from `results/batch_probe.json` **[T4]**.
- Simulator validity: predicted vs measured CPU timings within ~3% (numbers in walkthrough Section 3). After the T4 run, compare the T4 measurements with the calibrated simulator too.

## 5. Contributions
- Say plainly which parts you designed/decided, which code was AI-assisted (this repository was written with an AI coding assistant, Claude, from your direction), and what you verified yourself (you ran it on the T4, read the traces, chose the final configuration).
- Reused code: transformers' Qwen2 model and DynamicCache; the organisers' `prepare_inputs.py`, `setup_t4.py`, public workloads and canary.
