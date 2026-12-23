# What is left to gain, and what the literature says (15 Dec 2026)

## Where the points are lost now
Measured on the T4 (results/random_t4.json, 20 held-out random traces): 36.64 of 40, all exact.

| Lost on | Why | Lever that stays exact |
|---|---|---|
| Pressure, 4-5 streams decoding at once (5 traces at 15-17 pts) | A steady stream waits for one decode of every other stream plus one prefill chunk between its tokens. Floor = (streams x decode) + chunk. Scheduling can only move work, not remove it. | A cheaper decode |
| Burst with 1 request or sparse arrivals (2 traces at 10-15 pts) | Nothing waits on anything else; first-token time is just prefill time. | A cheaper prefill |

Simulator, same costs for everything except the optimized engine's decode (held-out seeds 100-159):

| Optimized decode / chunk | Score of 40 |
|---|---|
| 21.8 / 34.2 ms (today, measured) | 36.2 |
| 17 / 32 ms | 38.1 |
| 14 / 31 ms | 39.1 |
| 12 / 30 ms | 39.5 |

So almost all of the remaining score is decode speed.

## Ideas checked against the literature

1. **Batch-invariant kernels** (Thinking Machines, "Defeating Nondeterminism in LLM Inference", 2025). They make results independent of batch size by fixing every reduction order. But they are only consistent with *each other*; they do not reproduce the ordinary cuBLAS single-request kernels the judges' oracle uses, and they cost ~20% matmul speed. Our own T4 probe (results/exactness_probe.json) shows batching and speculative verification flip 5-9 of 192 prompts, all at near ties (margin <= 0.0156). **Rejected.**
2. **Speculative decoding / prompt lookup** (Leviathan et al. 2023; prompt-lookup decoding). Verifying k tokens in one pass is a different shape from the oracle's single-token decode: 5-8 of 192 prompts flipped on the T4. **Rejected.**
3. **Chunked prefill and stall-free scheduling** (Sarathi-Serve, OSDI 2024), **token-delivery QoE** (Andes, 2024), **SRPT-style preemption** (FastServe, 2023). Already in the design: 128-token chunks, the gap clock (protected streams), the slot clock (shortest remaining first). The start-up gap fix (round 4) was the last scheduling gap the simulator could find.
4. **CUDA graphs** (vLLM piecewise graphs). Done in round 3 (decode 33.9 -> 18.8 ms).
5. **Overlapping CPU work with GPU work** (vLLM v0.6 "async output processing": CPU-side work was 62% of decode time on H100 and overlapping cut time per token 8.7%; SGLang's zero-overhead scheduler; TensorRT-LLM's overlap scheduler). Our decode still waits for each token before the CPU starts preparing the next forward. Weight reads alone take ~10-12 ms of the 18.8 ms on a T4 (3.1 GB at ~250-320 GB/s), so up to ~6 ms per decode is CPU time that could overlap. **Same kernels, same order, one CUDA stream: exact by construction. Built and measured in round 5: no gain (see below).**
6. **Graphs for partial prefill chunks** (the last chunk of most prompts is shorter than 128 and runs eagerly). Would help the 1-request Burst case, but needs a graph per length (127 shapes x 29 graphs) captured up front, a minute or more of start-up and extra memory. Kept as a fallback if round 5 is not enough.
7. **A preallocated KV cache / attention inside the graph** (vLLM's full-graph mode). Needs an attention kernel that reads a padded buffer: a different kernel from the oracle's, so not bitwise safe. **Rejected.**

## Round 5: pipelined token readback
- The executor queues a forward and returns at once; the token is copied to pinned host memory asynchronously with a CUDA event.
- The engine emits a token right after the NEXT forward has been queued, so the CPU's launch work for forward N+1 overlaps the GPU's work for forward N. All tokens of a step are emitted inside that step (the brief's commit rules are unchanged), in the order they were computed.
- Cost estimates for the scheduler become max(GPU time, CPU time) per forward, measured with CUDA events.
- Baseline is unchanged (synchronous, no graphs). `DOTC_PIPELINE=0` turns it off.
- CPU tests: 16 passed; stress 2,415/2,415 exact including a pipelined variant.

### T4 result: exact, but no gain, so it is OFF by default (`DOTC_PIPELINE=1` to try it)
- Decode, 4 streams round-robin: 19.31 ms synchronous vs 18.90 ms pipelined. So after the CUDA graphs the T4 decode is **GPU-bound**: almost all of the ~19 ms is GPU time (3.1 GB of weights in 19 ms is ~165 GB/s, plus 28 small eager attention calls), not CPU time. My estimate of ~6 ms of hidden CPU time was wrong.
- Random traces: 36.41/40 vs 36.64 without it (noise level), all exact. Burst a little better, Pressure worst gaps a little worse: emitting each token one forward later adds jitter to the commit times, and the worst gap is what is scored. Public pair still 40/40 (Pressure gap 402.8 -> 182.9 ms, Burst TTFT 8633 -> 2621 ms).
- Conclusion: with one request per forward and the oracle's own kernels, the T4 is now limited by the GPU arithmetic and memory traffic of exactly the computations the oracle does. The remaining exact levers are small (graphs for partial chunks: a few ms on the last chunk of each prompt). The engine is at its practical limit; the remaining effort is best spent on the report.

## Sources
- Thinking Machines Lab, Defeating Nondeterminism in LLM Inference (2025): https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference
- Agrawal et al., Sarathi-Serve, OSDI 2024: https://arxiv.org/abs/2403.02310
- Liu et al., Andes: QoE in LLM text streaming (2024): https://arxiv.org/abs/2404.16283
- vLLM v0.6.0 performance update (async output processing, multi-step scheduling): https://vllm.ai/blog/2024-09-05-perf-update
- TensorRT-LLM overlap scheduler: https://nvidia.github.io/TensorRT-LLM/latest/features/overlap-scheduler.html
- vLLM CUDA graphs design: https://docs.vllm.ai/en/latest/design/cuda_graphs/
- PyTorch SDPA tutorial (kernel selection by GPU): https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html

---

# Deep pass (18 Dec 2026): everything checked, ranked

Method: re-read the brief and scoring rules line by line, measured where each lost point comes from (simulator at the T4's measured costs, 60 held-out traces per family, plus the T4 logs), then searched the literature in three rounds (scheduling, exact speed-ups, newer speculative/deterministic serving) and tested each candidate in the simulator or against the T4 data before ranking it.

## What the rules allow (and forbid) that matters here
- Allowed: admission order of our own choosing ("admit up to eight"), scheduling on each arrived request's length and output budget, observed queue and cache state, prefix reuse within a replay, compiled code and graphs kept across replays.
- Forbidden: buffering ready output ("emit as soon as host-ready"), inferring cohort/family from ids or release patterns, reading future arrivals, reusing prompt state across trials. (So detecting "this is a Pressure trace" is out, and our round-5 pipelined readback, which emitted one forward late, was also close to the "buffering" line: it stays off.)
- 30 of the 100 points are not latency: report 20, live check 10.

## Where the remaining latency points are lost (simulator, held-out seeds 100-159)
- Pressure traces with 4 steady streams and 1 newcomer at offset 0: worst gap 123-151 ms vs baseline ~180 ms. Floor for any schedule that keeps exact single-request forwards: a prefill chunk c lies inside one gap of every steady stream, and the 4 streams' next tokens after it are serial, so worst gap >= c + 4d = 34 + 4 x 21.8 = 121 ms. These traces are already at the floor (max ~1.5x of baseline).
- Pressure traces where newcomers keep decoding alongside the steady streams: here the newcomers' decodes sat in every steady round. **Fixable** (below).
- Burst traces with 1-3 requests: first-token time is just prefill time; the only lever is a faster (exact) prefill, mainly the partial last chunk.

## Ranked candidates

| # | Idea | Source | Exact? | Measured / simulated effect | Verdict |
|---|---|---|---|---|---|
| 1 | **Seniority tiers**: only the oldest-arriving streams are protected; later arrivals decode in leftover budget | FCFS/aging in fairness schedulers (Token Latency Fairness 2026; Aging in chunked-prefill scheduling 2026) | Yes (scheduling only) | Sim: 36.19 -> **37.74**/40 (seeds 100-159), 36.4 -> 37.9 (0-59), 36.3 -> 37.8 (200-299); no guard failures; public 40/40 | **Built (round 6), needs T4 run** |
| 2 | CUDA graphs for partial prefill chunks (lengths 1-127) | vLLM piecewise graphs | Must be checked bitwise per length | Helps 1-3 request bursts and the newcomers' last chunk; needs 127 captured shapes during warmup | **T4 probe added** (notebook step 13) before building |
| 3 | Shorter steps so new arrivals are seen sooner (arrivals are only delivered between steps) | Brief: "delivery at the next driver step counts in TTFT" | Yes | Worst request's delivery delay is 0-110 ms in sim; matters only for small sparse bursts | Possible small gain; not built |
| 4 | Shortest-job-first admission (output budget is known) | SRPT/learning-to-rank schedulers (Fu et al. NeurIPS 2024; TRAIL) | Yes | Sim: Burst unchanged (big bursts already capped at 20), Pressure -0.16 | Rejected |
| 5 | Python GC freeze to remove pauses | vLLM gc utilities | Yes | T4 logs: worst steady gaps are 142-148 ms with next-largest within 5 ms, i.e. structural, no GC spikes | Not needed |
| 6 | Overlap CPU and GPU work (pipelined readback) | vLLM async output, SGLang/TensorRT-LLM overlap | Yes | T4: 19.31 -> 18.90 ms, Pressure jitter worse | Rejected (round 5) |
| 7 | Concurrent streams / nano-batching (decode beside prefill) | NanoFlow (OSDI 2025) | NanoFlow splits batches (new shapes): no. Two unchanged kernels on two CUDA streams: only if cuBLAS stays deterministic per stream | T4 chunk is GPU-bound (~30 ms of compute), decode GPU-bound too: little idle hardware to overlap on 40 SMs; high engineering risk | Not pursued |
| 8 | Batching, speculative decoding (draft model, prompt lookup, EAGLE-style) | Leviathan 2023 etc. | No: 5-9 of 192 prompts flipped on the T4 | Rejected (measured) |
| 9 | Batch-invariant / deterministic kernels; verified-speculation determinism | Thinking Machines 2025; SGLang deterministic mode; LLM-42 (2026); SamePath (2026) | Deterministic only against their own fixed path, not against the oracle's standard kernels | Rejected |
| 10 | Logits only for the last position of a chunk | Common serving trick | No: lm_head M=1 vs M=128 is not bitwise equal (T4 probe) | Rejected |
| 11 | Faster kernels, fused QKV, other attention backends, TF32/reduced-precision flags | Various | No: different kernels, different rounding | Rejected |
| 12 | Detect the Pressure family and trade Burst slack for Pressure gaps | Score-cap reasoning | Exact, but forbidden by the brief | Rejected |

## Non-latency points (30 of 100) - cheapest remaining points
- Report (20): each of the four checks needs concrete evidence. We have: a rerunnable command (README), a one-mechanism ablation (two-clock scheduler off, everything else equal), counters and decision traces (`counters`, `decision_trace` in practice.json), and several measured negative results (batching flips, pipelined readback) for "limits".
- Live check (10): `bench/live_check.py` prints timestamps and the scheduler's reasons for a mini-trace like the judges'; rehearse explaining one decision (for example a `gap clock` vs `TTFT clock` line) and one counter.

## Additional sources (deep pass)
- Fu et al., Efficient LLM Scheduling by Learning to Rank, NeurIPS 2024: https://neurips.cc/virtual/2024/poster/93127
- Jumping the Line: Exploiting Length Predictions in LLM Scheduling (2026): https://arxiv.org/html/2610.03430
- VelServe: Taming Decode Jitters with Tail-Calibrated Scheduling (2026): https://arxiv.org/pdf/2611.18392
- Fairness-Aware and Latency-Controllable Scheduling for Chunked-Prefill LLM Serving (2026): https://arxiv.org/pdf/2606.09061
- Token Latency Fairness: Performance Isolation for Multi-Tenant LLM Serving (2026): https://arxiv.org/html/2609.18112
- NanoFlow, OSDI 2025: https://arxiv.org/abs/2408.12757
- LLM-42: Determinism with Verified Speculation (2026): https://arxiv.org/html/2601.17768
- SGLang deterministic inference: https://lmsys.org/blog/2025-09-22-sglang-deterministic/
- vLLM GC utilities: https://docs.vllm.ai/en/v0.31.0/api/vllm/utils/gc_utils/

---

# Second deep pass (18 Dec 2026, evening): what the first pass missed

Method this time: instead of searching for new ideas first, I re-read the scoring rules line by line, looked at the
decision trace of the worst Pressure gap on the T4 (`tools/make_figures.py`, `decision_strip.png`), replayed the weak
held-out traces in the simulator event by event, and only then searched the literature for the one lever that is
left (running two forward passes at the same time). Then I reflected on each verdict against the rules again.

## New findings, ranked by expected points

| # | Finding | Exact? | Evidence | Status |
|---|---|---|---|---|
| 1 | **Gap-budget off-by-one.** `fits()` checked "longest-waiting protected stream's wait + this work <= G" but forgot that stream's own next decode. That let one extra decode (a junior, a guard or a slot-clock decode) into a round that also had a chunk, so the worst gap was c + 5d instead of the c + 4d floor. Seen on the T4 public run: the worst gap (140 ms) holds s0 twice (gap clock + slot clock) plus a chunk. | Yes (scheduling only) | Simulator, official points of 40 with guards: seeds 0-59 38.18 -> **38.47**, 100-159 37.79 -> **38.39**, 200-259 37.58 -> **38.30**; with faster T4 costs (19 / 30 ms) 100-159 38.82 -> 39.17, 300-359 39.07 -> 39.27. Pressure gains, Burst within -0.07. No guard failures, public 40/40. | **Built, T4 confirmed:** random rehearsal 37.84 -> 38.67/40 together with row 2 (Pressure 18.85 -> 19.40); public worst gap 130.5 ms (was 136.7) |
| 2 | **Skip the output head on non-final chunks.** Only the last chunk of a prompt needs logits. For the others the last segment (last layer's o_proj + MLP, final norm, lm_head over 128 rows, ~18% of a chunk's FLOPs) writes no KV, so skipping it cannot change any cache value. Its two inputs are stashed (768 KB) so the token can still be computed bit-identically if a later request's whole prompt equals that 128-aligned prefix. | Yes by construction; the build-time self-check now also runs the skip + finish path and compares logits and caches bit for bit | CPU: 18 tests + 2,415/2,415 stress outputs exact, including a test that forces the stashed-token path. Simulator (4.5 ms saved per chunk): +0.05 / +0.33 / +0.27 of 40 on three seed sets. | **Built, T4 confirmed:** inner chunk 28.97 vs 34.13 ms with the head (-5.1 ms, 15%); stashed-token path used twice on the public Burst trace, exact |
| 3 | **Seed cost estimates at warmup.** The scheduler's cost estimates started from rough guesses (25 / 45 ms) and learned online. Now the graph build times 3 chunks of each kind and 9 decodes and seeds the estimates, so the first timed replay budgets with real costs. Machine property, not prompt state, so allowed. | Yes | Small robustness gain (first of three runs) | Built |
| 4 | **Run the newcomer's chunk at the same time as the decodes (two CUDA streams).** First pass dismissed this a priori. New evidence: Drift / PD-multiplexing runs prefill and decode kernels concurrently on SM partitions and measures contention below 7% at p90 (max 17%) on A100; only two memory-bound kernels contend. Nexus, Bullet and RAPID-Serve do the same without modifying kernels. Unchanged kernels on unchanged inputs give the same bits; the hazards are cuBLAS workspace sharing (fixed by capturing the two graphs on different streams) and allocator reuse across streams. | Yes in principle, must be verified | Measured on the T4 (step 15). On the weak Pressure traces (4 steady + 1 newcomer, 1.3-1.6x of baseline) a round of 4 decodes + 1 chunk would need to shrink from ~110-120 ms to <= ~95 ms for full points: that is 20% overlap. | **Rejected (measured on the T4):** all flavours exact, but rounds only 2.1% shorter (0.3% on a second run); high priority and a helper thread were slower. `results/concurrency_probe.json` |
| 5 | **Exactness risk: how the judge's oracle computes the first token.** `model(...)` computes the output head on every row of the last chunk (what we do); `generate()` passes `logits_to_keep=1` (last row only). Different matrix shape, possibly different bits. No official Qwen canary is in the organisers' Drive yet. | n/a | Not yet measured on the T4. | **Closed (T4):** 1000 prompts, last-row bits differ for 997, first token differs for 0; `generate(prefill_chunk_size=128)` matched on all 60 tried. `results/oracle_style_probe.json` |
| 6 | Shorter steps so arrivals are delivered sooner (first pass #3) | Yes | Simulator: `max_step_ms` 400 / 60 / 0 give identical scores (38.39 vs 38.39 vs 38.39; 38.47 vs 38.45 vs 38.45). FIFO prefill means a newcomer waits behind older prompts anyway. | **Rejected (measured)** |
| 7 | Patience: hold the newcomer's chunks until a steady stream finishes, so no chunk sits inside a 4-stream round | Yes | Arithmetic with the Pressure TTFT guard (p95 TTFT <= 125% of baseline): the slack is ~k x 117 ms for a k-chunk newcomer (<= 0.7 s), but waiting for the shortest steady stream takes (out - 4) x 4d >= 12 x 80 ms ~ 1 s. Fails the guard in almost every case and a guard failure is 0 points. | **Rejected** |
| 8 | Green contexts (fixed SM split between decode and prefill) | Probably (same kernels) | CUDA docs allow 7.x devices (SM counts in multiples of 2); PyTorch 2.12 has a beta API. Whether a graph captured in the primary context can replay in a green context is unclear. | **Not available:** this PyTorch build says green contexts need CUDA 12.8+ (wheel is cu126) |

## Reflection: what each remaining point would take

- Latency (40): rehearsal 37.84 on the T4 before this round, 38.67 after it (rows 1-3; the simulator had said about +0.5). Beyond that only row 4 can move the weak Pressure traces (single newcomer, steady streams at the c + 4d floor) and the sparse Bursts.
- Exactness (30): exact on every T4 run so far, against our own oracle. The one open question is row 5.
- Report (20) and live check (10): these are now the largest pool of points, and they depend on the report and the rehearsal, not on more engine work. Built for them this round: one-command reproduction (`run_practice.py` tokenises the inputs itself), a clean baseline memory number (baseline runs before any graph exists), decision traces for trial 1 of every variant (so the ablation can be compared with the optimized run event by event), `tools/make_figures.py` (four figures), and an in-notebook `LiveSession` that loads once and then runs the judges' file in seconds, printing every timestamp and the decisions inside the worst gap.

### After the T4 run (18 Dec, late)

- Latency: **38.67/40** on the 20 held-out traces (was 37.84), all exact; public pair 40/40 (Burst 3.10x, Pressure 3.26x).
- Exactness: exact on every T4 run, and the one open risk (row 5) is closed.
- Idle probe (step 15b, `results/idle_probe.json`): after >= 1 s idle the SM clock drops 1455 -> 585 MHz and the first prefill is 38% slower (26.7 -> 36.8 ms); a tiny keep-alive kernel every 5 ms did not prevent it. **Not built.** It costs no points in our rehearsal (the slowest request of each weak trace is not one that follows an idle gap; see report-notes). A heavier keep-alive would keep the GPU busy during waits whose end the engine cannot know, so it could still be running when the judges' baseline replay starts on the same GPU; warming the GPU inside `make_engine` only helps if the judges pause between runs, which we cannot measure, and would favour our engine over the baseline. Reported as a limit instead.
- The four traces short of full points are the two known floors: a Burst with 1 request or 5 sparse requests (first-token time is just prefill time), and Pressure with 4 steady streams + 1 newcomer (c + 4d). Rows 4 and 8 were the only levers left for these, and both are out. Engine work should stop here; the remaining points are in the report (20) and the live check (10).

## If this research is not enough

Claude's **Research** mode in claude.ai (and the deep-research skill when sub-agents are allowed) runs many searches in parallel and writes a cited report; use it with the question "single-GPU concurrent prefill/decode on Turing (T4) with CUDA streams or green contexts: measured interference and bitwise determinism". Semantic Scholar and Connected Papers are good for following citations from Drift and Nexus.

## Sources (second pass)

- Drift / PD-Multiplexing: Optimizing SLO-oriented LLM Serving with PD-Multiplexing (2025): https://arxiv.org/html/2504.14489v1
- Nexus: Proactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving (2025): https://arxiv.org/html/2507.06608v5
- Bullet: Boosting GPU Utilization for LLM Serving via Dynamic Spatial-Temporal Orchestration (ASPLOS 2026): https://arxiv.org/abs/2504.19516
- RAPID-Serve: P/D Intra-GPU Disaggregation (2026): https://arxiv.org/html/2601.11822v1
- CUDA green contexts (driver API; 7.x needs SM counts in multiples of 2): https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html
- PyTorch green contexts (beta): https://docs.pytorch.org/docs/2.12/generated/torch.cuda.green_contexts.GreenContext.html
- Taming Bitwise Behavior in GPU Kernels with Tensor Core (2026), on why the kernel choice, not M itself, sets a GEMM's bits: https://arxiv.org/pdf/2609.11356
- transformers `generate()` passes `logits_to_keep=1` (generation/utils.py, `_supports_logits_to_keep`) and chunks prefill with `prefill_chunk_size`.

## Cross-check with an outside research report (18 Dec, user-supplied, partial run)

The user ran a separate research session with the prompt in `research-mode-prompt.md` (the full deep-research run did not
start, so it is targeted searches plus arithmetic). Point by point against this repository:

| Its point | Verdict here |
|---|---|
| Lower bound: any extra item of length x inside a round of 4 live protected streams gives some stream a gap >= x + 4d; the 150 ms traces sit ~40 ms above the ~106 ms floor because two unprotected items land in one window | Agrees with our floor argument and is exactly the round-8 budget fix (`own_decode`: at most the chunk OR one extra decode per window). Added the audit it asks for: `bench/run_random.py` now records what ran inside each Pressure trace's worst gap (printed for traces short of full points), and the live check prints the same. |
| Cost estimates should follow the card's temperature (hot T4 decodes ~7% slower) | Already so: online moving averages with weight 0.2 on each new measurement; warmup calibration only seeds them. |
| Test for a clock penalty after idle; keep-alive kernel if it exists | New probe `tools/probe_idle.py` (notebook step 15b). Build only if the penalty is > 2 ms and the keep-alive removes it. |
| Profile CPU gaps in a decode; full-decode graphs with KV as views of a flat buffer | Already measured: pipelined readback (CPU fully overlapped) only took decode 19.31 -> 18.90 ms, so CPU gaps are ~0.4 ms. Not worth the stride risk. |
| Two streams / green contexts: small gain on a T4 because a 128-row GEMM is near the T4's roofline ridge (~128 vs ~200 FLOP/byte), so both jobs stream weights; cuBLAS reproducibility is only promised per SM count; graph hangs reported with green contexts | Plausible, and it lowers the expected gain of our probe. The probe stays (3 minutes) because it measures instead of guessing; green-context run now has a 5-minute timeout. PyTorch already keeps per-stream cuBLAS workspaces; we also capture the two graphs on separate streams. |
| MPS, clock locking, L2 persistence | Agree: not applicable (root / 4 MB L2 vs 3 GB of weights / judge's machine). |
| Exact batching by reproducing cuBLAS's reduction order (arXiv 2609.11356) | Agree: a research project, not before the freeze. |
| "The engine passes exactness on all practice traces, so it already matches the oracle" | Not quite: our exactness is measured against our own oracle (`dotc/oracle.py`, `model(...)` with all-row logits). The judge's oracle has not been published; that is why `tools/probe_oracle_style.py` (step 14) measures how often the other common style (`logits_to_keep=1`) would change a first token. |

## Third pass (round 9, 18 Dec night): looking where we had not looked

Method: list every layer of the system (hardware, numerics, scheduling, rules and scoring, robustness, report),
mark what earlier rounds covered, and attack the gaps. Every scheduling idea is re-tested in the simulator at
today's T4 costs (decode 20.97 ms, chunk 33.26 ms, inner chunk 28.79 ms, baseline 36.6 / 37.9 ms), on three seed
sets (0-59, 100-159, 200-259), with the official points formula and guards. Then reflect on each verdict.

### What limits the score now (simulator, worst-gap audits of the weak held-out traces)

Pressure 101, 107 and 109 (4 steady streams + 1 newcomer) all have their worst gap = one newcomer chunk + one
decode of each of the 4 steady streams (c + 4d, 118-124 ms in the simulator, 115-127 ms on the T4) against a
baseline of ~190-205 ms, so they need <= ~102 ms for full points. This is the proven floor for one-at-a-time
forwards. Sensitivity (simulator): every 1 ms off a decode is worth about +0.1 of 40; 3 ms off a chunk about
+0.3; decode 18 ms + chunk 30 ms would be about +0.5. So only faster forward passes can still add points.

### Verdicts

| # | Area | Idea | Evidence | Verdict |
|---|---|---|---|---|
| 1 | Scheduling | **Wait for a steady stream to finish** before prefilling the newcomer, so its chunks run in rounds of 3 decodes (c + 3d ~ 96 ms). Rejected in round 8 by arithmetic (guard slack ~0.7 s); re-checked because the simulator shows the real Pressure TTFT-guard slack is 1.2-1.5 s on these traces. | Fixed waiting windows (0.6-2 s): -0.0 to -1.2 of 40, with 1-4 TTFT-guard failures per 60 traces. Even an engine told the exact guard limit (impossible in reality): -0.06 to +0.08. | **Rejected (measured)** |
| 2 | Scheduling | **Protect streams that already started while their same-time peers still prefill** (attacks the start-up gap 3c + d). Rejected in round 4 at old costs; re-checked. | -0.07 / +0.04 / -0.02 of 40. Turning the cohort rule off instead: -0.4 to -1.4. | **Rejected (measured)**; the current rule stays |
| 3 | Rules / metric | Nearest-rank p95 ignores the slowest request when a Burst has >= 20 requests. | Those traces are already at full points (2.7-5.2x). Exploiting it would also be gaming the metric. | **Rejected** |
| 4 | Rules / metric | Estimate the guard by simulating the published baseline on the requests seen so far ("shadow baseline"). | Benchmark-specific, and row 1 shows no gain even with the exact limit. | **Rejected** |
| 5 | Hardware | **Where does a decode's 19-21 ms go?** Never profiled at kernel level. Reading the 3.1 GB of weights at the T4's measured ~236 GB/s takes ~13 ms, so ~6-8 ms is something else: many small kernels, the eager attention, KV-cache concatenation, or GPU idle time while Python launches the eager attention. | Not measured yet. | **T4 probe written** (`tools/probe_kernels.py` Part A, notebook step 15c). If the GPU idles several ms per decode, the fix is fewer Python launches in the eager attention (same ops, same bits). |
| 6 | Hardware + numerics | **Share each weight block between streams through the L2 cache, exactly.** Batching rows changes cuBLAS's kernel (all 5 shapes failed in `results/batch_probe.json`), but splitting a matrix into blocks of ROWS might keep the same kernel per output, so each output stays bit-identical. Then a round runs block by block, 4 streams per block: one read from memory (236 GB/s) and three from L2 (1,270 GB/s). No batching and no new kernels: only the order of the same calls changes. | Not measured yet. Paper estimate: the 4-stream weight-read time of a round could drop from ~52 ms to ~20 ms, so c + 4d of ~117 ms might fall to ~85 ms. | **T4 probe written** (Parts B and C). Build only if gate/up/down blocks are bitwise exact AND the round is <= 0.75x. Engineering: ~2 days (a multi-stream decode path with per-stream eager attention, checked bit for bit at build), so the decision must come by 20 Dec. |
| 7 | Numerics | **Exact batching by reproducing cuBLAS's order of additions** in our own kernel (FPRev, USENIX ATC 2025, reveals the order with O(n) to O(n^2) test calls; tensor cores add in 4+1 groups on Volta-class GPUs). The synapse project does this on CPU ("row t of gemm equals gemv on row t, bit for bit"). | Would cut a round of 4 decodes to about one decode, the biggest possible win. But it needs a hand-written tensor-core kernel matching cuBLAS's split and order for 8 matrix shapes. | **Future work** (weeks, not days). Good for the report's "limits" section. |
| 8 | Numerics | Accept an approximate (batched) token when the top-2 logit margin is large, recompute otherwise. | The approximate pass also writes slightly different KV-cache values, so every later token drifts and no margin can certify it. Safe only for the last token of a request: tiny gain. | **Rejected** |
| 9 | Hardware | Lock GPU clocks (`nvidia-smi -lgc`), real-time CPU priority, or a keep-alive kernel between arrivals. | They change the judge's machine or could run into the judge's own baseline run. | **Rejected** (the idle clock drop is reported as a limit) |
| 10 | Robustness | The partial-chunk graphs used a fixed 4.8 GB budget. On a GPU with less free memory (another process, a second model loaded) they could fill memory and leave too little for the timed runs. | Code review. | **Fixed:** budget = min(4.8 GB, free memory - 1.5 GB), recorded as `partial_budget_mib`; on the Colab T4 nothing changes. |
| 11 | Robustness | Official Qwen canary (four reference tokens) to confirm our oracle. | Checked the organisers' Drive folder again on 18 Dec night: still only the participant kit. | Nothing to do |

### Reflection

- The scheduler is done: three different attacks on the last weak traces (rows 1, 2, 4) fail even with
  information a real engine cannot have. This is a useful finding in itself for the report: the remaining loss
  is a hardware floor, not a scheduling mistake.
- The two new ideas that remain (rows 5 and 6) are both about the forward pass, not the scheduler, and both keep
  every arithmetic operation identical to the oracle's. Row 6 is the unexpected one: it uses the hardware cache
  instead of batching, so it never changes how any number is computed, only when.
- One 3-minute T4 run (step 15c) answers both. Without it, the honest expectation is 38.7/40 on held-out traces.

### Sources (third pass)

- Jia et al., "Dissecting the NVIDIA Turing T4 GPU via Microbenchmarking" (2019): L2 4 MiB, L2 load bandwidth ~1,270 GB/s, global memory ~220 GiB/s measured (320 GB/s peak): https://arxiv.org/abs/1903.07486
- Xie et al., "Revealing Floating-Point Accumulation Orders in Software/Hardware Implementations" (FPRev, USENIX ATC 2025): https://arxiv.org/abs/2411.00442
- synapse PR 16, a batched gemm bit-identical to gemv on CPU (same operations in the same order): https://github.com/branes-ai/synapse/pull/16
- "Cache-Resident LLM Inference in GB-Scale Last-Level Caches" (2026), keeping decode weights cache-resident (CPU LLC, batching): https://arxiv.org/abs/2606.25353
- PyTorch SDPA with grouped-query attention (`enable_gqa`): https://dev-discuss.pytorch.org/t/added-grouped-query-attention-to-scaled-dot-product-attention-api/2340

### Round 9 T4 results (kernel probe, `results/kernel_probe_log.txt`)

- **A decode at context ~600 (20.9 ms wall, 19.9 ms GPU busy, 1,593 kernels):** weight matrix-vector products
  ~13.7 ms (3.09 GB at ~225 GB/s, about 95% of the T4's measured ~236 GB/s, so the oracle's own kernels cannot go
  faster); ~1,300 small elementwise kernels 4.25 ms; attention in float32 ~1 ms; norms' reductions 0.46 ms; KV
  concatenation 0.42 ms; GPU idle ~1 ms. Decode grows ~1.2 ms per 270 tokens of context (19.3 / 21.0 / 22.3 ms
  at 300 / 600 / 830).
- **An inner 128-token chunk (31.2 ms wall, 30.0 ms busy):** tensor-core matrix products ~18.6 ms, memory-efficient
  attention 3.0 ms, elementwise 6.4 ms, KV concatenation 1.1 ms.
- **Row 6 (L2 sharing) rejected:** splitting a matrix into row blocks keeps the bits only for k/v (already small),
  gate/up at >= 1,120 rows (3.3 MiB) and down at >= 384 rows (6.6 MiB); q/o and the output head change bits at
  every block size. With nothing exact that fits the 4 MiB L2, the interleaved round took the same 55.1 ms.
- **Row 5 answered, and the one lever left: the ~1,300 small kernels.** Built in round 9 as **merged kernels**
  (`dotc/fused.py`): RMSNorm with the residual add before it (9 kernels -> 5, the mean and rsqrt stay PyTorch's),
  SiLU x up (2 -> 1), rotary embedding for q and k (10 -> 2). ~500 fewer kernels per forward. Each merged kernel
  does the same IEEE operations in the same order with the same rounding points as PyTorch's separate kernels
  (float32 math, round to half where PyTorch stores a half, no fused multiply-add), and SiLU uses the same CUDA
  exp() as PyTorch's kernel. At graph build: SiLU is checked over all 65,536 half values, the other kernels on
  random and extreme inputs, then the whole-forward self-check against transformers; any difference and the
  engine keeps the unmerged graphs (`fused_note` says why). `DOTC_FUSED=0` turns it off. CPU tests: bit-identical
  under Triton's interpreter (`tests/test_fused.py`). Simulator: decode -2 ms and chunk -2 ms is worth about
  +0.4 of 40.
- **T4 verdict on the merged kernels (20 Dec): kept.** `fused_note: ok`, public traces ALL EXACT, all 20 random
  traces and all 18 practice runs exact. ON vs OFF on the same graphs: decode 19.65 vs 21.09 ms, chunk 27.18 vs
  29.62 ms, inner chunk 25.07 vs 27.77 ms. Random rehearsal 38.67 -> 39.62/40 (about 39.5 with the round-8
  baselines, so ~0.85 is real against the simulator's +0.4-1.1); public Burst 3.55x, Pressure 3.41x.
- **What is left after round 9 (0.38 of 40 on the rehearsal):** Pressure 101 / 107 (one newcomer chunk + 4
  decodes ~103-108 ms vs ~100 ms needed; the chunk cannot be split without leaving the oracle's chunk boundaries)
  and Burst 104 (a single 59-token request: 23.9 ms vs 21.75 ms needed; one forward plus launch overhead). The
  remaining unmerged pieces (the RMSNorm mean, softmax in attention) are reductions, whose summation order is
  PyTorch's own and is not guaranteed to be reproducible in a hand-written kernel, so merging them would put
  exactness at risk for well under 1 ms.

## Round 10 (20 Dec): the decode's attention path

- **What the T4 actually runs for a decode's attention.** transformers' sdpa wrapper passes `enable_gqa=True`
  when there is no mask (every decode). PyTorch 2.12's backend choice (`sdp_utils.cpp`): flash attention needs
  sm80+, the memory-efficient kernel requires equal query and key/value head counts for dense inputs
  (`check_batch_size_and_num_heads_dense<false>`), so the T4 uses `_scaled_dot_product_attention_math`
  (`attention.cpp`): `.to(float32)` of q, k, v; `q * sqrt(scale)`; `repeat_interleave` of k and v from 2 to 12
  heads; `K^T * sqrt(scale)`; `matmul`; `_safe_softmax`; `matmul`; `.to(float16)`. Later prompt chunks have a
  mask, so they use `repeat_kv` + the memory-efficient kernel (the `fmha_cutlassF` in the chunk profile).
- **Cost model check.** The conversions, repetitions and scaling rewrite ~29 KB per cached token per layer at
  every decode: 812 KB per token over 28 layers, ~3.7 us per token at the T4's ~220 GB/s, plus ~1.5 us for the
  two products that must read the float32 copy anyway. Measured slope: 5.5 us per token. It matches.
- **Exact way out:** keep the float32, 12-head, scaled keys and the float32 12-head values per request and add
  one row per step (`dotc/shadow.py`). Element-by-element results are the same whenever they are computed; the
  shadow uses the memory order PyTorch's own elementwise output has (TensorIterator keeps the input's layout),
  so `torch.matmul` issues the same cuBLAS call with only a different distance between heads. Verified on CPU
  against forced math attention; the T4 check at graph build compares with the plain transformers decode.
- **Simulator:** +0.24 of 40 on the held-out seeds 100-109, +0.03 on two other seed sets.
- **Considered and not built:** a preallocated float16 cache instead of `torch.cat` (~0.3 ms per decode, but
  prefix reuse and adoption copy these tensors, so more risk for little gain); computing the output head on the
  last rows only (the head is bandwidth-bound at ~2 ms whatever the row count, so nothing to win); a cheaper mask
  call (18 us); merging the RMSNorm mean or the softmax (reductions: PyTorch's summation order cannot be
  guaranteed in a hand-written kernel).
- **T4 verdict (20 Dec): kept.** `shadow_note: ok`, all exact (graph check, 18 practice runs, 20 random traces).
  Decode ON vs OFF: 17.05 / 17.95 ms at ~128 tokens, 17.71 / 19.68 at ~512, 18.61 / 22.40 at ~1024 (the predicted
  ~3.7 us per token). Rehearsal 39.50/40 raw; against the averaged baselines of three runs: 39.66 (round 9:
  39.55). What is left: one 59-token request (24.2 ms vs ~21 needed) and the Pressure start-up gap (3 chunks +
  1 decode) on single-newcomer traces. Both are made of forwards that must stay identical to the oracle's.


## Round 11 (20 Dec): stricter traces, and two ways to get exact batching back

- **Strict traces** (`bench/strict.py`, 27 hand-built traces at the edges of the official envelope; simulator with
  T4 cost tables from the round-10 logs; `bench/run_strict.py` runs them on the T4). Most still score 20/20. Two
  kinds do not:
  - a lone long prompt (or prompts that never overlap): B2/B4/B11 1.34x = 13.4/20. With nothing else running, the
    only difference from the baseline is the speed of a 128-token chunk (ours ~26-29 ms, baseline ~36 ms);
  - Pressure where the 4 steady streams have long prompts and few outputs: P4 (768 tokens, 12 outputs) 0.96x =
    9.6/20, P2/P5 ~1.6-1.7x. The steady streams finish before newcomers pile up, so the baseline's worst gap stays
    small (~113 ms), while ours is bounded below by a round of 4 single decodes (4 x 17.8 ms) plus a chunk.
  Both limits come from running one request per forward, which the oracle's bits seemed to require.
- **Where batching broke before, and where it might not.** Earlier probes compared 8 or 128 rows against ONE row
  (a decode): cuBLAS then switches from a matrix-vector kernel to a tensor-core matrix kernel and the bits change.
  Two cases were never tested:
  1. *Several 128-row chunks in one product.* The tensor-core kernels add each output's K products in a fixed
     chain of 8-wide steps; unless cuBLAS splits K between blocks (split-K), the chain does not depend on the
     number of rows. Then the rows of a 768-row product equal the rows of six 128-row products, and a forward can
     carry several chunks: linears over all rows, norms and attention per chunk with the oracle's shapes.
     `tools/probe_multichunk.py` checks every projection shape, the norms, and whole forwards (on CPU the whole
     multi-chunk forward already matches the chunk-by-chunk forward bit for bit).
  2. *Several decode rows with the matrix-vector kernel's own order.* If we knew in which order cuBLAS's decode
     kernel adds the products, a kernel of ours could read each weight once and compute every stream's row in
     exactly that order. `tools/probe_gemv_order.py` recovers the order with FPRev's trick (Xie et al., USENIX ATC
     2025): put +B and -B at two positions and a tiny u elsewhere; the u's that meet B before -B are swallowed, so
     the output counts the products outside the subtree where the two positions meet. One call answers thousands
     of such questions (one per output row); every pair is asked for the 1536-long rows, so the whole tree can be
     rebuilt (`tools/gemv_order_fit.py`) and checked bit for bit offline on saved random inputs. Validated on CPU:
     the rebuilt CPU order reproduces all 192 test outputs, with and without bias.
- **Side finding:** Triton 3.7 compiles `tl.dot` for sm_75 to plain FMA instructions (no tensor cores), so a
  hand-written Triton matrix kernel cannot copy cuBLAS's tensor-core arithmetic on the T4. Idea 1 therefore keeps
  cuBLAS and only changes the row count; idea 2 needs no tensor cores (matrix-vector products use FMAs).

## Round 12 (20 Dec): several chunks per forward, built behind a switch

- `dotc/multi.py` + engine support (`DOTC_MULTI`, on by default, decided at graph build): full 128-token chunks the
  policy runs back to back are collected and run as one forward. Built only if `failing_linears` (rows of each
  projection with 256-1024 rows vs 128) and `check_multi` (whole passes vs plain transformers chunk by chunk:
  every layer's K/V and the logits) pass bit for bit; kept only if a 6-chunk pass is faster than 6 single chunks.
  Final chunks are finished by the single path's own last graph segment. Shorter last chunks stay on the single
  path.
- Collected chunks run before anything that needs them: any decode, any cache reuse, the end of the step, 8
  chunks. With `DOTC_MULTI_FINALS` (on) a prompt's last chunk is held too, so streams that arrived together get
  their first tokens from one pass and start streaming together (the Pressure start-up gap of 3 chunks + 1 decode
  disappears when the steady prompts are full chunks).
- Simulator (T4 costs, multi pass assumed 6 + 19 ms per chunk, to be replaced by the T4 calibration): lone
  768-token prompt 1.34x -> 1.89x (13.4 -> 18.9/20); strict mean 18.16 -> 19.03; held-out random Burst 19.42 ->
  19.56, Pressure 19.75 -> 19.88; no guard or exactness failure.
- CPU: 28 tests (new `tests/test_multi.py`, including a negative control where one chunk's mask is wrong), stress
  sweep 2415/2415 exact.

## Round 13 (20 Dec): several streams' decodes in one pass, built behind a switch

- Why: a Pressure round decodes 4 steady streams one after another, and each decode reads all 3 GB of weights
  (~13 ms of the ~17 ms). One pass that reads every weight once for all streams would make a 4-stream round
  ~28 ms instead of ~68 ms, if every row keeps the bits of its own single-stream decode. Stacking rows into one
  cuBLAS product does not (it switches from the matrix-vector kernel to a matrix-matrix kernel).
- `dotc/bdecode.py` (`DOTC_BDECODE`, on by default, decided at graph build): a decode pass for B streams in which
  every linear layer goes through a pluggable row-exact multi-row product, RMSNorm runs per row (its mean's
  summation split depends on the row count: PyTorch's reduction picks a 512-wide block for one row and 128-wide
  blocks for four), rotary embedding and the other elementwise steps run over all rows, q/k/v are copied into the
  single-stream layouts and attention runs per stream (float32 shadow when the single path uses it), then the
  output head and argmax per row. Segments between attentions are captured as CUDA graphs, one set per B.
- Candidates for the multi-row product, tried in order at build: an exact multi-row GEMV kernel (`dotc/gemv.py`,
  to be written from the cuBLAS summation order that `tools/probe_gemv_order.py` recovers on the T4), then one
  strided-batched cuBLAS call with the weight broadcast (`bcast_linear`, what `tools/probe_bcast_batch.py` tests).
  A candidate is kept only if `check_bdecode` (B streams of different context lengths, several steps, every logit
  and every cache value vs plain transformers decodes) passes for every B = 2..8, and a 4-stream pass is under
  0.9 x 4 single decodes. On CPU the reference product (B one-row calls, exact by construction) is used, so the
  tests check everything around the product.
- Engine: decodes of different streams are collected (each gets its token's place reserved) and run as one pass
  before any prompt chunk, before a second decode of the same stream, before anything reads a collected token,
  and at the end of the step. A request whose last decode is collected is released only after the pass.
- Policy: `est_round_ms` prices a round as one pass; "ride-along": once a step runs a decode pass, every other
  decoding stream joins it (one more row costs a few ms where a separate decode costs a whole pass). Without it,
  24 one-token prompts (B7) got worse: one overdue junior per step, decoded alone, starved the queue.
- Simulator (T4 costs; pass assumed 13.5 + 3.5 ms per stream, to be replaced by the T4 build timing): strict mean
  19.03 -> 19.43 on top of round 12 (P4 1.07x -> 1.59x, P5 -> 2.85x, B7 -> 4.3x, P2 -> 2.13x); random seeds
  0-59 Burst 19.76 -> 19.81, Pressure 19.88 -> 19.95; held-out 100-139 Pressure 19.88 -> 19.92; no guard failure.
  With a slower pass (15 + 5 ms) still +0.2 on the strict mean. P11 (start-up gap: 3 one-chunk prefills before the
  first round) and P4 (floor = one pass + one 128-token chunk ~ 60 ms vs 113 ms baseline) remain below 2x.
- CPU: 36 tests (new `tests/test_bdecode.py`: fp32/fp16, with and without the shadow, B = 2, 3, 8; a negative
  control where one [B, K] product must fail the check; engine runs vs the oracle; late release), stress sweep
  2415/2415 exact with batched decoding on.
- Waiting on the T4: whether the broadcast call is exact and faster (probe_bcast_batch, and the build itself
  reports `bdecode_note`), and the GEMV summation order for the kernel.
- Prepared for the T4 order data (20 Dec, later): `tools/gemv_family.py` names a matrix-vector kernel's
  summation order as a parameter set (lanes L, vector width V, interleaved or blocked layout, one running sum /
  one per vector slot / one per (iteration mod U, slot), how those are added up, lane tree by halving or
  neighbours, warp combination), and `fit_shape` finds the sets whose tree equals the recovered tree (K = 1536) or
  agrees with every anchor answer (K = 8960), and that reproduce cuBLAS's saved outputs; it writes
  `dotc/gemv_params.json`. `dotc/gemv.py` is the Triton kernel for B rows that follows a parameter set with explicit
  adds (fp16 x fp16 products are exact in float32, so FMA or not does not matter). Tested on CPU under the Triton
  interpreter on the float32 sums before rounding (random fp16 outputs almost never reveal an order: the negative
  control shows the float32 comparison does), and the fit recovers hidden orders from synthetic probe data.
  `tools/check_gemv.py` is the T4 check (every row vs F.linear for B = 1..8 on real weights, timing, whole batched
  decodes). If cuBLAS's order is outside the family, the fit says so and the family grows.

## Rounds 11-13 on the T4 (21 Dec, `results/*` from Colab step 17)

- Strict traces (16 quick + 2 heavy, 3 runs each): all exact. Burst mean 15.73/20 (simulator 16.05), Pressure
  18.12/20 (simulator 17.87); P1 (24 x 768, maximum load) and B6 both 20/20, peak 11.2 GB, within the 90 s limit.
  Weakest: lone long prompts (B2 1.27x, B4 1.34x, B11 1.13x), P4 0.95x (start-up gap: 3 final chunks + 1 decode).
  The simulator tracks the T4 within about 0.3 points per family.
- Round 12 (several chunks per pass) is exact on the T4 but slower, so the build turned it off by itself
  (`multi_note`: 6 chunks in one pass 206 ms vs 6 x 26 ms). Why: the multi-chunk probe shows cuBLAS picks other
  kernels when the row count changes for q/k/v/o/down (128 x 256 tiles at 768 rows, split-K at 128 rows for k/v),
  so those must stay per chunk; only gate/up/lm_head keep their bits, and sharing those saves little. The idea is
  dead on this stack. Side finding: the output head over the last 2-16 rows of a full chunk gives the same last row
  as over all 128 rows.
- Round 13, broadcast call: exact for q/o/gate/up/down (it runs the same gemv2T kernel), not for k/v/lm_head (they
  use a different kernel alone), and barely faster (no weight sharing). Turned off by the build, as designed.
- Round 13, cuBLAS's adding order (tools/probe_gemv_order.py), clean data (no fractional answers):
  q/o/gate/up (gemv2T_kernel_val<...,128,16,4,4>): 16 lanes, lane l takes positions l, l+16, ...; its 96 products are
  summed as 3 running sums of 32 (K tiles of 512) added in order; the 16 lane totals are added left to right.
  k/v and down: 32 lanes (positions mod 32), one running sum each, lanes combined by halving (16, 8, 4, 2, 1).
  lm_head: 8 lanes, one running sum each, halving. `tools/gemv_family.py` found these as exact tree matches (down
  from every anchor answer) that also reproduce cuBLAS's saved fp16 outputs with and without bias; written to
  `dotc/gemv_params.json`. The kernel (`dotc/gemv.py`, now with K-tile segments and a left-to-right lane fold)
  reproduces cuBLAS's saved outputs on all six shapes under the CPU interpreter. Next: `tools/check_gemv.py` on the
  T4 (Colab step 18): every row vs F.linear on real weights for B = 1..8, launch-setting search, and whether the
  build switches batched decoding on.

## Round 13 on the T4 (21 Dec, `results/gemv_check*`, `results/graph_check_r13_log.txt`, Colab step 18)

- The multi-row kernel is exact: every row equals F.linear on that row alone for all seven projections of layers 0,
  14 and 27 and the output head, for B = 1..8, random inputs at three scales and real hidden states; whole batched
  decodes (B = 2, 4, 8) give the plain decodes' logits, tokens and caches. The build switched batched decoding on.
- But it is slow per call: 2-2.5x slower than cuBLAS on one row (q_proj 0.147 vs 0.055 ms, gate 0.38 vs 0.18,
  output head 3.8 vs 2.4), flat up to 4 rows. One pass: 2 streams 39 ms (one by one 35-37), 4 streams 40 ms (71-72),
  8 streams 62-65 ms (141-145). Rows 5-8 cost more because the kernel pads them to 8.
- Simulated with these measured pass times, batched decoding loses: strict Pressure 18.58 -> 17.61. Two reasons.
  (1) A pass of 2 costs more than 2 single decodes, and the start-up gap grows: the first stream's second token now
  waits for a whole 40 ms pass. (2) The policy, after a junior was decoded by the starvation guard just before a
  chunk, did not let the other started streams ride along.
- What the pass costs is almost all kernel time (pass of 2 and of 4 cost the same), so the fix is a faster exact
  kernel, not a different schedule. With a kernel at cuBLAS speed, pass ~ 19-22 ms for 2-4 streams, 26 for 8 (the
  "fast" table below).

## Round 14 (21 Dec): an exact decode kernel in plain CUDA

Why the Triton kernel is slow: each loop step loads one fp16 value per thread (a [rows x 16 lanes] tile), and
Triton picks the thread layout, so loads are 2 bytes wide and there is little work in flight. The order of
additions does not force that: it only fixes which products each lane adds and in which order, not which thread
does it.

- `dotc/gemv_cuda.py`: a thread owns G neighbouring lanes of one output row (G = 8: one 16-byte load per step gives
  one product for each of its lanes, for every input row). Each lane keeps its own float32 running sum in loop order
  (per K segment for q/o/gate/up, segments added in order); fmaf is exact here because fp16 x fp16 products are
  exact in float32. The lane sums go to shared memory, and one thread per (row, input row) adds them in the family's
  order (left fold for q/o/gate/up, halving for k/v/down/lm_head), adds the bias in float32 and rounds once. Same
  arithmetic, value for value, as the Triton kernel, including the zero every sum starts from.
- Compiled at run time with the NVRTC library that ships with PyTorch (no CUDA toolkit or headers needed: fp16 is
  converted with two PTX instructions), loaded with PyTorch's own module loader, launched on the current stream so
  it is captured in the decode's CUDA graphs. Compiles in 0.1-0.6 s; no register spills for the T4.
- Tested without a GPU: the same source compiles with g++ (HOST_EMU) and runs the two phases thread by thread;
  `tests/test_gemv_cuda.py` compares it bit for bit with the numpy emulator of each family (float32 sums and fp16
  outputs, with and without bias, B = 1..8, several launch settings) plus a negative control. 44 CPU tests pass.
- `tools/tune_gemv_cuda.py` (Colab step 19): for each shape and B = 2..8 tries G in {2, 4, 8}, 32/64/128 threads
  and 2/4/8 steps loaded ahead, keeps the fastest setting whose float32 sums equal the Triton kernel's and whose
  outputs equal F.linear per row, checks the winners again on three layers with real hidden states, and writes
  `dotc/gemv_cuda_tune.json`. `dotc/gemv.linear` uses an entry only if it exists (else Triton). DOTC_GEMV_CUDA=0
  turns it off. The whole-decode check at graph build still guards everything.
- Policy: ride-along now also runs when the starvation guard starts a pass just before a chunk (it was only checked
  once, earlier in the step). While nothing is protected yet (a cohort starting up) and batched decoding is on,
  juniors are served after 1.0 instead of 1.5 x (round + chunk): a pass serves all of them for about one decode.
- Simulator, strict traces (27), mean / Burst / Pressure, pass-time tables: off 18.16 / 17.83 / 18.58;
  measured round-13 kernel 17.77 / 17.89 / 17.61 (before the policy fix); "mid" {2: 26, 4: 28, 8: 36 ms}
  18.45 / 17.63 / 19.47; "fast" {2: 19.5, 4: 21.5, 8: 26 ms} 18.75 / 17.89 / 19.83 (P4 0.96x -> ~1.0x, P5 1.62x ->
  1.72x). Held-out random 100-139 Pressure: off 19.75, mid 19.96, fast 20.00 (Burst unchanged, 19.42-19.43).
  The build measures the real pass times and the engine batches only when the pass beats one-by-one.

## Round 14 on the T4 (21 Dec, `results/gemv_cuda_tune*`, `graph_check_r14_log.txt`, `strict_r14_t4*`, Colab step 19)

- CUDA kernel: every launch setting tried was exact (float32 sums equal the Triton kernel's, outputs equal F.linear
  per row); the winners passed the second check (layers 0/14/27 + head, real hidden states, B = 2..8) and whole
  batched decodes for B = 2, 4, 8. Per call at B = 2 it is as fast as cuBLAS on ONE row (q 0.029 vs 0.031 ms, gate
  0.118 vs 0.116, down 0.110 vs 0.112, head 2.47 vs 2.91), 2-3x faster than the Triton kernel, and grows slowly
  with B (B = 8: q 0.059, gate 0.165, down 0.133, head 5.09). `dotc/gemv_cuda_tune.json` (35 entries) committed.
- One pass (build calibration): 2 streams 20.7 ms, 3: 25.1, 4: 31.2, 5: 39.6, 6: 48.0, 7: 53.3, 8: 60.6; single
  decode 17.4. Graph check: 2 streams 1.57x, 4 streams 2.12x, 8 streams 2.17x faster than one by one.
- Strict traces on the T4 (16, 3 runs each): Burst 15.73 -> 16.27, Pressure 18.12 -> 18.86, all exact, peak 10.9 GB.
  P2 1.89x, P5 3.23x, P4 0.95x -> 1.20x. Simulator with the measured pass table: strict Pressure 18.58 -> 19.30;
  random Pressure 19.75 -> 20.00 (held-out 100-139) and 19.83 -> 20.00 (seeds 0-59); Burst unchanged.
- What is left in a pass: the linears for 8 rows cost about 21 ms, the rest (~5 ms per stream) is per-stream work:
  attention runs eagerly, one stream at a time (about 12 small launches per stream and layer), and the norms run per
  row. With that cut to ~1 ms per stream ("r14lo" table) the simulator gives P4 1.74x and strict Pressure 19.79.

## Round 15 (21 Dec): the per-stream part of a batched pass

A pass grows by about 6-7 ms per extra stream on the T4, although the linears for 8 rows cost only ~21 ms in all.
Per stream and layer, attention runs eagerly (it changes shape every token, so it cannot be in a CUDA graph):
cache append (2 launches), shadow update (K copy, x sf, V copy), query (to float32, x sf), two products, softmax,
output conversion: 11 launches plus view operations, ~28 x 8 = 224 rounds of them for an 8-stream pass. That points
at the CPU (launch overhead), not the GPU.

- Built: the elementwise steps now run for all streams at once inside the CUDA graphs (`DOTC_BDEC_STAGED`, on by
  default): the new token's K*sf and V rows go to a staging buffer, the scaled query is written in the single-stream
  layout, and the float32 -> float16 conversion of all outputs runs at the start of the next graph piece. Outside
  the graphs, per stream and layer: cache append, ONE copy into the shadow (K and V now sit side by side in one
  tensor), two products and the softmax (`dotc/shadow.attend_staged`). Same operations on the same numbers, so
  the bits cannot change; CPU tests (bitwise vs plain decodes, float16 and float32, with and without shadow) pass,
  and leaving out the x sf step makes them fail (negative control). The build-time check guards the T4.
- `tools/profile_bdecode.py` (Colab step 20) measures, for 2/4/8 streams, staged vs round 14: wall time, CPU launch
  time and summed GPU kernel time, so we see whether the pass waits on the CPU.
- Simulator on the rehearsal seeds 100-109 with the round-14 pass table: Pressure 19.22 -> 20.00, Burst 19.43 (same).

## Round 15 on the T4 (22 Dec, `results/bdecode_profile*`, `graph_check_r15_log.txt`, `random_r15_t4*`, Colab step 20)

- Profile (wall / CPU launch / GPU kernels, ms): 2 streams staged 20.9 / 9.2 / 18.9 vs round 14 21.4 / 15.0 / 19.3;
  4 streams 25.9 / 21.8 / 25.7 vs 39.1 / 36.3 / 23.9; 8 streams 47.2 / 42.7 / 36.5 vs 76.6 / 72.2 / 36.8. Single
  decode 18.4 / 18.5 / 17.4. So round 14's pass was waiting on the CPU (launch time ~ wall), and staging the
  elementwise steps in the graphs took 13 ms off at 4 streams and 29 ms at 8. At 8 streams the CPU is still the
  limit (42.7 vs 36.5 ms of GPU work). Largest GPU items at 8 streams: the multi-row kernel 18.1 ms, cuBLAS's
  attention products 2.4, copies 2.0, cache appends (cat) 1.3. All exact.
- Graph check: one pass 2 streams 21.5 ms (1.65x vs one by one), 4 streams 28.6 (2.46x), 8 streams 44.4 (3.18x).
  Build tables vary between builds (one had 7 streams at 66 ms next to 8 at 39): build timing now uses 5 runs and
  never lets a smaller pass cost more than a larger one.
- Random rehearsal on the T4 (seeds 100-109, 3 runs each, all exact): 39.83/40 (Burst 19.83, Pressure 20.00, all
  10 Pressure traces at full marks). Before batched decoding on the same seeds: 39.62 (round 9) / 39.50 raw (round
  10). Only seed 104 burst (a single 59-token request, 1.83x) is short of full marks.

## Round 16 (22 Dec): an exact tensor-core product for prompt chunks? (probe)

With round 15's pass times the simulator gives strict Pressure 19.67/20 (P4 1.61x the only gap) and random Pressure
20/20 on the T4. The points left are lone prompts in Burst (B2/B4/B11 1.34x, B5 1.42x): their first-token time is
pure prefill, and a 128-token chunk is ~24 ms of cuBLAS products that we must reproduce bit for bit. cuBLAS is
inefficient at exactly 128 rows (round 12 probe: 33.5 ms of linears at 128 rows vs 18.4 per 128 at 512 rows) and
changes kernels with the row count, which is what breaks batching.

Idea: the T4 kernels (turing_fp16_s1688gemm_fp16_*) all use one tensor-core instruction, HMMA.1688. Its internal
adding is fixed hardware; a kernel only chooses which 8-wide K slices go into which accumulator and in which order,
and how accumulators and bias are combined. A kernel of our own issuing the same instruction (PTX mma.sync
m16n8k8) with the same choices should reproduce cuBLAS's bits for ANY number of rows, so several chunks (of one
or several requests) could share one product. `dotc/tc_gemm.py` is the probe kernel with every such choice as a
parameter (92 variants); `tools/probe_tc_gemm.py` (Colab step 21) lists cuBLAS's kernels per row count and tests
every variant on random, real and order-revealing inputs (two huge products of opposite sign among ones).
`tests/test_tc_gemm.py` checks the fragment indexing on CPU with a stand-in for the instruction.

Overfitting check in the same step: a T4 rehearsal on seeds 200-209, never used by any round. Prediction from the
simulator before the run (round 15 pass table): Burst 18.69, Pressure 20.00 (off: 18.74 / 19.99); on seeds
100-109 the simulator was 0.3 below the T4 on Burst.

## Round 16 on the T4 (22 Dec, `results/tc_gemm_probe*`, `random_seed200_t4*`, `strict_r15_t4*`, Colab step 21)

- Unseen seeds 200-209 (never used by any round), 3 runs each, all exact: 38.63/40, Burst 18.63, Pressure 20.00.
  Prediction written before the run: Burst ~18.7, Pressure ~20.0 (simulator with the T4 cost tables: 18.82 /
  20.00). No sign of overfitting to the seeds used for tuning. The two Burst traces short of full marks are lone
  long prompts (seed 200: 2 requests, 512 tokens, 1.25x; seed 206: 1 request, 313 tokens, 1.38x).
- Strict traces with round 15, all exact: Burst 16.04, Pressure 19.69 (round 14: 16.27 / 18.86). P4 1.20x -> 1.75x.
  Weak Burst traces are still the lone long prompts (B2 1.29x, B4 1.40x, B5 1.58x, B11 1.14x).
- Tensor-core probe: no variant exact everywhere, but a partial match and a clear diagnosis.
  - gate (and so up) and the output head: the one-chain order (one float32 accumulator, 8-wide K steps in order,
    bias added in float32 once) matches cuBLAS bit for bit at 128 rows and at 59-768 / 16-768 rows, on random,
    real and order-revealing inputs. It fails only where cuBLAS switches kernel family (gate at 16 rows: wmma
    16x16; head at 59 rows: 128x64 sliced).
  - q, o, k, down: no variant matched. Their order-revealing answers (results/tc_gemm_probe.npz) show why: a pair of
    huge products that cancel in one chain gives inf (q, o, down) or NaN (k) exactly when the two products fall in
    different contiguous K slices. At 128 rows: q and o 2 slices of 768; down 5 slices of 1792; k 12 slices of 128.
    At 256 rows q/o use 320-wide slices, down 896, k 256. So cuBLAS splits K ("split-K"), rounds each slice's
    result to fp16, and combines: inf means the later slice adds onto the earlier slice's fp16 result inside the
    kernel (serial split-K: +inf + finite = +inf); NaN means the fp16 partial results are summed afterwards (the
    splitKreduce kernel seen in the profile: +inf + -inf). The probe variants only split inside float32, which is
    why none matched.

## Round 17 (22 Dec): our own fast kernel with cuBLAS's slices

`dotc/tc_fast.py`: a tiled tensor-core kernel (block tile BM x BN rows of x and W, warp tile WM x WN, shared-memory
K tiles of 32, next tile loaded while the current one is multiplied). Every output is computed as the same chain of
HMMA.1688 steps as cuBLAS's 128-row kernels, cut into the same K slices (run-time `slice_k`); slice results are
combined in registers by one of the candidate rules (serial fp16 with the bias in the first or last slice; reduce
of fp16 or float32 partials with the bias at either end). Since an output's chain does not depend on how many rows
are in the call, one call over n x 128 rows gives row for row what n 128-row cuBLAS calls give: several chunks of
one or several prompts could share each product, exactly.

CPU checks (`tests/test_tc_fast.py`, g++ with the same stand-in for the instruction as round 16): the kernel equals
the round-16 one-chain kernel's slice sums combined by `tc_fast.combine`, bit for bit, for 3 tile configurations, 59
and 130 rows, 1/3/4 slices (uneven last slice) and every rule; the rules give different bits (negative control;
only bias-placement twins inside one float32 sum agree); all 8 tile configurations compile for sm_75 without
register spills.

`tools/probe_splitk.py` (Colab step 22): A. slice scan for every row count 2-128 and every shape in one call each
(all products 1 except one cancelling pair per output column at neighbouring 8-steps; columns that differ from our
one-chain kernel mark slice boundaries; checked on the CPU against the emulated kernel); B. which combine rule
matches F.linear on random, real and order-revealing inputs at 21 row counts; C. our kernel's exactness at 128 rows
and over 256-768 rows chunk by chunk, timed against cuBLAS for each tile configuration, with the total for 28
layers' linears. It writes `results/tc_fast_plan.json` for the engine (round 18 if exact and faster).

## Round 17 on the T4 (22 Dec, `results/splitk_probe*`, `results/tc_fast_plan.json`, Colab step 22)

- Slice scan (every row count 2-128): q/o one chain at 2-16 rows (wmma), 16-wide interleaved splits at 17-64
  (64x64 sliced1x4 kernel), 2 slices of 768 at 65-128. down: one chain 2-16, 32-wide interleave 17-64, 8 slices of
  1152 at 65-78, 5 of 1792 at 79-128. gate/up: one chain except 12-16 and 28-58 rows (sliced kernels); head one
  chain except 17-64. k/v: reduce-kernel splits by row count (6, 5, 8, 12 slices), and at 105-128 rows identical
  input rows give different answers (row-dependent split).
- Combine rules: q = serial with the bias added in the last slice; o and down = serial; gate/up/head = one chain
  with float32 bias. Each matches F.linear exactly at every row count 65-128 tested, on random inputs at three
  scales, real hidden states and order-revealing inputs. k/v: reduce of float32 partials then fp16(fp16(t) + b) at
  33-100 rows, of fp16 partials at 2-32; at 112-128 no rule matched (they stay on cuBLAS).
- Our kernel (dotc/tc_fast.py) is bit-exact for q, o, gate, up, down and the head in all 8 tile configurations, at
  128 rows and over 256-768 rows against cuBLAS chunk by chunk: several chunks can share one product exactly. But
  it is about half cuBLAS's speed: 28 layers' products 62.4 vs 32.0 ms for one chunk, 221 vs 192 ms for six chunks
  in one call (isolated calls, event timing).

## Round 18 (22 Dec): the same bits, faster (`dotc/tc_prefill.py`)

Same chains and serial combine as round 17, with ldmatrix.x4 fragment loads, two shared-memory stages (one
barrier per K tile), warp tiles up to 64 x 64 and the running fp16 slice value kept in the output (read-add-write
by the owning thread, like cuBLAS's serial split-K). CPU test: bit for bit equal to round 17's kernel for all 11
tile configurations, partial row tiles, uneven slices and every bias placement (`tests/test_tc_prefill.py`). The
64 x 64 warp tiles spill a few registers (64-100 bytes); kept as candidates. `tools/tune_tc_prefill.py` (Colab
step 23): exactness per configuration and row count, best configuration per shape -> `dotc/tc_prefill_tune.json`,
and one layer's seven products for 1-6 chunks in a CUDA graph: cuBLAS chunk by chunk vs ours (k, v on cuBLAS).

## Round 18 on the T4 (22 Dec, `results/tc_prefill_tune*`, Colab step 23): exact, but the speed ceiling is low

- All 11 tile configurations of `dotc/tc_prefill.py` are bit-exact for q, o, gate, up, down and the head at 128-768
  rows against cuBLAS chunk by chunk (real and random inputs). So the order of cuBLAS's 128-row products is fully
  known and reproducible for any number of rows (k/v excepted).
- Speed, one layer's seven products in a CUDA graph (ms): 1 chunk cuBLAS 0.874 / ours 1.288; 4 chunks 3.228 /
  4.622; 6 chunks 4.691 / 6.414 (ours 0.73x). Per call our kernel reaches about half of cuBLAS's large-row speed
  (gate at 768 rows: 1.82 vs 0.88 ms).
- The ceiling matters more than our kernel: inside a CUDA graph cuBLAS chunk by chunk is already efficient. Even
  cuBLAS itself over all 6 chunks at once (not exact) takes 3.872 vs 4.691 ms: only 1.21x. At 28 layers that is at
  most ~4 ms saved per chunk of ~24 ms, and only with a kernel as good as cuBLAS's. The earlier hope (round 12:
  33.5 ms vs 18.4 per 128 rows) came from timings outside CUDA graphs, which include launch gaps.
- Decision: multi-chunk products are not built into the engine. A lone long prompt's first token is bound by
  128-row products that are already as fast as cuBLAS runs them inside graphs, so B2/B4/B5/B11 are near their floor
  under exactness. Kept as research result: the exact split-K order (report material), tools and tests.

## Round 19 (22 Dec): the T4-vs-simulator gap on B11, and prompt chunks on the shadow

- Diagnosis on the T4 (`tools/diagnose_trace.py`, `results/diagnose_trace_log.txt`, Colab step 25): B11's slow
  first token (196-211 ms in the round-16 strict run) did not come back: long request 159-162 ms, newcomer 49-52 ms,
  as the simulator says (170 / 55). It was run-to-run variation, not a scheduling or engine fault.
- The timelines show two real costs. (1) A chunk's time grows with its context: 23.3 ms at 256 tokens, 24.9, 26.5,
  27.2 ms at 640 (B2, P4). PyTorch's math attention (no fused kernel takes grouped-query attention on a T4) converts
  the whole cached K and V to float32, repeats them 2 -> 12 heads and scales K, for every chunk, exactly what round
  10 removed for decodes. (2) A request's first chunk is 3-5 ms slower than its second (P4: 29.2 vs 25.2 ms for s1,
  s2, s3; B5 31-34 ms), although its attention is the smallest.
- Built (1): `shadow.attend_prefill`. A chunk's attention runs on the request's float32 shadow with the same
  operations PyTorch's math path runs (scaled float32 query, product with K^T*sf, the mask added as 0 / -inf, the
  is_causal case as ones(n, L).tril() like PyTorch, _safe_softmax, product with V, rounding to fp16). Only the new
  rows are added (all rows when the shadow is behind: copied prefix, eager chunk). The executor passes the request's
  final length (prompt + outputs, known at arrival), so the shadow is allocated once and the decode continues on it
  (no rebuild at the first decode either). Start-up check `check_prefill_shadow` (every chunk's logits and 8
  decodes after, on 5 prompt lengths incl. partial chunks and a stale shadow) or it stays off; `DOTC_PREFILL_SHADOW=0`.
  CPU tests (math path forced): bit-exact in float32 and float16, negative control caught, whole engine exact with
  every shadow allocated once. Expected: ~0.7 ms per 128 tokens of context per chunk, ~10 ms per 768-token prompt.
- (2) is profiled in the same Colab step (`tools/probe_prefill_shadow.py`).

## Round 19b on the T4 (22 Dec, `results/prefill_shadow_probe*`, `results/strict_r19_t4*`, Colab step 26)

- The prompt-chunk shadow failed its start-up check ("logits differ at context 130, chunk at 128") and stayed off,
  so nothing inexact ran: every strict trace was exact. The reason is in the profile: only a request's first chunk
  (no mask, is_causal) takes PyTorch's math path. Later chunks get a mask from transformers, so transformers repeats
  K and V to 12 heads itself and PyTorch picks its memory-efficient kernel (`fmha_cutlassF_f16_aligned_32x128_rf_sm75`,
  0.77 ms for 28 layers at context 256). My round-19 reading ("math attention re-converts the cache every chunk")
  was wrong for chunks; attend_prefill is removed.
- First-chunk overhead explained: first chunk wall 29.9 ms, 701 kernel launches, math attention 3.2 ms of GPU time;
  second chunk 26.3 ms, 232 launches.
- Strict P4 fell from 75 ms (round 15) to 109 ms in 2 of 3 runs (1.11x). In those runs the start-up gap was two
  chunks plus a pass: after a batched decode, s2's and s3's last chunks ran back to back. The first batched passes
  took 32-33 ms on the T4 against 21-24 ms in the build-time table (each stream's first decode builds its shadow
  for the whole 768-token prompt). The executor learns a pass-time scale from measured passes, and that scale carries
  over to the next engine in the same worker: run 1 taught it "passes are slow", so in runs 2 and 3 the starvation
  guard waited longer and let the second chunk through. A sim with 33 ms passes reproduces it (128 ms worst gap).
- Rejected in the simulator: making the starvation guard count the junior's own pass (fixes P4, but Burst traces
  with many streams lose up to 16 points: b108 p95 TTFT 158 -> 2156 ms) and lowering junior_alone_factor_bdec
  (B7 -4 points). The fix belongs in the cost, not the policy.

## Round 20 (22 Dec): first chunk in one graph, shadow filled during the prompt, head on the last rows

- First-chunk graph (`graphs.capture_first`, `DOTC_FIRST_GRAPH=0` off): with an empty cache, the attention reads
  only the chunk's own k and v, which have a fixed size, so segments 0-27 and all 28 attentions are captured as one
  graph. The attention gets torch.cat([empty, k]), exactly what DynamicLayer.update returns, and runs through
  transformers' own sdpa function with no mask (what create_causal_mask returns for an empty cache), so PyTorch takes
  the same is_causal math path. After the replay the same k, v go into the cache with cache.update. The last segment
  (head) is the existing graph, fed by a copy of the body's last hidden state (the same copy finish() does). The
  start-up self-check runs again with the path on, or it is dropped. Expected: about 3-5 ms off every request's first
  token.
- Shadow fill (`shadow.fill`, the `prefill_shadow` flag, `DOTC_PREFILL_SHADOW=0` off): every prompt chunk, after its
  normal attention, adds its rows to the decode shadow with the same element-by-element steps the first decode would
  run, so a stream's first decode finds it complete. Start-up check `check_prefill_shadow`: chunk logits, the shadow
  complete after the prompt, 8 decodes on it. Expected: first batched passes back to the table time, a steadier P4.
- Pass-time scale: each pass's ratio to the table is clamped to 0.8-1.25 before the moving average, so one slow pass
  barely moves it.
- Head on the last 16 rows (`check_head_rows`, `DOTC_HEAD_ROWS=0` off): round 17 found cuBLAS computes the head as one
  chain for 2-16 rows and for 65-128 rows, so the last 16 rows alone get the same bits. At start-up each length
  65-128 is compared on real hidden states (cuBLAS against cuBLAS); only passing lengths use it. Expected ~1 ms off
  every last chunk (head 3.1 ms at 128 rows).
- CPU: 79 tests pass (new: tests/test_first_chunk.py; fill and first-path variants in tests/test_shadow.py and
  tests/test_fused.py), stress 930/930 + 10/10 exact. T4: Colab step 27 (canary, start-up time, on/off probe
  `tools/probe_round20.py`, weak strict traces, random seeds 300-304; the simulator predicts 20.0 for each of those).

## Round 20 on the T4 (22 Dec, `results/startup_check*`, `results/round20_probe*`, `results/strict_r20_t4*`, `results/random_seed300_t4*`, Colab step 27)

- Official canary: PASS (plain oracle and our engine both [16, 13, 220, 16]; versions equal the canary's).
- Start-up: model load 44 s (limit 300), first make_engine 71.5 s (limit 120, 49 s spare), warmup replay 0.3 s.
  Every start-up check passed: first-chunk graph ok, head on last rows ok for 64 of 64 lengths, shadow fill ok.
- On/off probe: the first-chunk graph saves nothing (128-token prompt 29.41 vs 29.19 ms, 768-token prompt 167.8 vs
  167.1): the round-19b "first chunk +3.5 ms" came from the profiler, not the engine. Shadow fill saves nothing
  either: the first batched pass of two fresh 768-token streams is 32.7 ms with or without it, and the second pass
  30.7 ms, so a 2-stream pass at context 768 simply costs ~31-33 ms (the build-time table, 20.7 ms, is measured at
  short contexts). Head on last 16 rows: last chunk 29.83 ms vs 32.97 in round 19b (inner chunk unchanged 25.2).
- Strict weak traces: B2 1.32x, B4 1.47x, B5 1.52x, B11 1.29x, B3 1.71x, P4 1.70x (16.95/20, back from 11.08;
  the clamped pass-time learning), all exact. Random never-seen seeds 300-304: 40.00/40, all 10 exact (simulator
  predicted 20.0 each).

## Round 21 (23 Dec): wavefront prefill, the chunks of one prompt in flight together

- Decision after round 20: the first-chunk graph and the shadow fill are exact but measured no gain, so both are off
  by default (`DOTC_FIRST_GRAPH=1`, `DOTC_PREFILL_SHADOW=1` turn them on). Head on the last rows and the clamped
  pass-time learning stay on.
- The angle: exactness is a property of each kernel (same inputs, same shapes, same kernel -> same bits), not of
  the order in which independent kernels run. Chunk c of a prompt needs, at layer l, only the earlier chunks'
  layer-l keys/values and its own layer l-1 output. So chunk c can run layer l while chunk c-1 runs layer l+1: a
  diagonal wavefront, critical path ~P + 28 layer steps instead of 28 x P. A 128-row chunk leaves most of the T4's
  40 SMs idle in its small products (q/o 12-24 thread blocks, k/v 2-16, down 1.5 waves), so chunks on separate CUDA
  streams can fill them. Unlike batching (rounds 2, 12, 18), no rows are merged, so no summation order changes.
- Built: `dotc/wavefront.py` (P chunk runners with their own buffers, one static key/value buffer per layer, one
  CUDA graph with S streams and an event per chunk and layer; attention on a contiguous copy of the keys/values,
  laid out exactly as DynamicCache's torch.cat, with the mask transformers builds for that chunk), and
  `check_wavefront` (cache and last logits against plain transformers). CPU tests: exact for P = 1-3 in float32 and
  bfloat16, negative control caught. `tools/probe_wavefront.py` (Colab step 28): P = 2, 3, 4, 6 and S = 1, 2, P,
  exactness and time against the engine's chunk-by-chunk prefill. S = 1 is the whole prompt as one graph without
  overlap (it shows what in-graph attention alone gives). Engine integration only if the T4 shows a clear gain.

## Round 21 on the T4 (23 Dec, `results/wavefront_probe*`, Colab step 28): exact, but no faster

- Canary PASS again; engine start-up 63.4 s of 120 (first-chunk graph and shadow fill off).
- Wavefront: exact in all 11 configurations (cache and logits against transformers, same first token). Time against
  the engine's chunk-by-chunk prefill: P=6 159.4-160.9 ms vs 157.1 ms with 2 streams (1.02x), 157.7 ms with 6
  streams (1.02x), 163.4 ms with one stream (0.97x). P=2-4 the same picture (0.96-1.03x).
- Reading: the "idle SMs" picture was wrong. Running two or six chunks at once does not make the GPU do more per
  millisecond, so a 128-row chunk already keeps the T4 busy (the earlier two-stream test, decode beside a chunk,
  gained 2.1%, the same message). One stream (whole prompt as one graph, attention inside) is even 3% slower than
  the piecewise graphs, so eager attention between graph segments costs nothing measurable either.
- Together with round 18 (merging all rows: at most 1.21x, and only with inexact bulk products) this closes the
  lone-long-prompt line under exactness: three independent measurements say a 768-token first token on the T4 costs
  about 160 ms whatever the arrangement. Not built into the engine.

## Round 22 (23 Dec): looking for zeros, then at short last chunks

- Guard audit (simulator, 400 Burst + ~330 Pressure traces from a broader generator than run_random: up to 60
  requests, spreads to 20 s, mixed steady lengths, many identical and prefix-sharing prompts; two pass-cost tables):
  no trace failed a 125% guard (worst makespan ratio 1.00 for Burst, 0.97 for Pressure), so no zero in sight. With a
  pessimistic pass table (33 ms passes) some mixed-length Pressure traces drop to 12-13 points; on the T4 the strict
  traces of that kind scored 20 (P8 3.21x, P9 4.61x in round 15), so the T4 is closer to the optimistic table.
- Next lever for Burst: a last chunk of 17-64 tokens costs nearly a full chunk (33 tokens 24.0 ms vs 7 tokens 18.9,
  128 tokens 33.0). Round 17: cuBLAS cuts long sums into 48-280 slices for 17-64 rows. `tools/probe_partial_cost.py`
  (Colab step 29) times every product shape at 1-128 rows with its kernel names, to see whether the slices cost real
  time (then an exact kernel with the same adding order could save ~5 ms on such chunks) or not.

## Round 22 on the T4 (23 Dec, `results/partial_cost_probe*`, Colab step 29): short last chunks are at their floor

- cuBLAS's "slices" at 17-64 rows are inside one kernel (`turing_fp16_s1688gemm_fp16_64x64_sliced1x4` for q/o,
  `128x64_sliced1x2` for down/head): warps of one thread block split the sum and combine it on chip. No partial sums
  go to memory, no extra reduce kernel (k/v use a tiny splitKreduce at every row count, 0.006 ms).
- Cost per call, 16 -> 17 rows: q 0.036 -> 0.060 ms, o 0.034 -> 0.058, down 0.127 -> 0.168, head 2.00 -> 2.35; gate/up
  unchanged. Per forward that is ~2.5 ms, matching the engine's last chunk 16 -> 17 tokens: 20.08 -> 22.22 ms.
  Engine last chunk by length: 1 17.7, 16 20.1, 33 23.0, 64 24.0, 65 25.1, 128 26.8 ms.
- So an exact kernel with cuBLAS's 17-64-row order could save at most ~2 ms, and only if it were as fast as cuBLAS's
  16-row kernel (our own kernels reached 0.5-0.73x of cuBLAS in rounds 17-18). Not worth building. Short chunks are
  bound by reading the weights (~0.6 ms per layer at 1-16 rows), like a decode.

## Round 23 (23 Dec): two probes, measurement only

Both ideas were left over from rounds 9 and 18; each has a catch, so this round only measures them on the T4
(Colab step 30, `round23.zip`). Nothing in the engine changes.

- **Clock keep-warm** (`tools/probe_keepwarm.py`). Round 9 found the T4's SM clock drops from 1455 to 585 MHz after
  about 1 s idle, making the next prompt 22-38% slower, and a tiny kernel every 5 ms did not hold the clock. This
  probe keeps one kernel running for the whole gap (polling a flag in pinned host memory, stopped when work
  arrives) in three strengths: one sleeping block, one busy block, one busy block per SM. It records the first-token
  time after 0.2, 1, 2 and 5 s gaps, the clock before work arrives and how long the spinner takes to stop.
  Catch: the baseline gets no such help, so using it would be a fairness choice for the user, declared in the report.
- **Early first token** (`tools/probe_early_token.py`). One whole-prompt pass is up to ~1.2x faster than 128-token
  chunks (round 18) but not bit-identical. If the top logit beats the second by far more than the fast pass ever
  differs from the exact one, the first token cannot have changed and could be sent early. The probe measures,
  over ~240 benchmark-like text prompts and 60 random ones (129-768 tokens), the largest logit difference, the
  margins, the flips and the pass rate of a margin gate at several thresholds, plus the timing of both paths.
  Catch: one wrong first token costs correctness points, so only a gate with zero flips and a large safety
  factor would be worth building.

## Round 23 on the T4 (23 Dec, `results/keepwarm_probe*`, `results/early_token_probe*`)

**Keep-warm.** First token in ms (median of 3) after an idle gap, by what ran during the gap:

| gap | none (59 / 768 tok) | sleep | busy1 | busyall |
|---|---|---|---|---|
| back-to-back | 26.3 / 166.4 | | | |
| 0.2 s | 24.2 / 161.3 | 24.5 / 161.8 | 24.1 / 161.2 | 24.1 / 162.5 |
| 1 s | 31.3 / 165.5 | 24.2 / 164.2 | 24.3 / 168.1 | 24.2 / 167.4 |
| 2 s | 33.2 / 208.2 | 24.4 / 174.3 | 24.2 / 184.9 | 24.1 / 192.4 |
| 5 s | 33.3 / 206.9 | 24.2 / 163.8 | 25.0 / 175.1 | 27.2 / 175.1 |

Clock before work: none 1590 (0.2 s), 1410 (1 s), 585 MHz (2 and 5 s); every spinner 1590 MHz. Stop time
0.20-0.45 ms. Power before work: none 34 W, sleep 48-55 W, busyall 50-57 W; busy spinners raise the temperature to
79-82 C, which slows long prompts (busyall 192 ms after 2 s). So the sleeping spinner is the right form, and the
clock drop is real and large (+29% on a 768-token prompt). Not built: public Burst arrivals span 240 ms (largest gap
80 ms) and Pressure 160 ms, so inside a replay the GPU never idles long enough; the only case is a pause before
the clock starts, which we cannot see. A spinner left running could also outlive our replay. Line closed unless the
user chooses otherwise (to be declared in the report).

**Early first token.** 240 benchmark-like text prompts (130-765 tokens) and 60 random-token prompts: 0 flips.
Largest |logit difference| over the vocabulary: text median 0.031, max 0.053; random max 0.059. Text margins
(top 1 - top 2) have quartiles 7.1 / 9.5 / 10.6, so a margin > 1 gate (17x the worst difference) passes 94%;
random prompts have small margins (median 0.44, gate > 1 passes 10%). But the whole-prompt pass, which cannot use
our CUDA graphs, is slower than the graphed chunks: 256 tokens 69.6 vs 63.9 ms, 512 154.1 vs 123.9, 768 258.0 vs
188.1. No faster path means no earlier token. Line closed.

## Round 26 (23 Dec): keep-warm built into the engine (the user's decision, declared in the report)

After round 25 the only traces still losing points were sparse ones (requests arriving alone, seconds apart),
and never-seen seed 404 (3 short requests over 2.1 s) scored 1.16x with times that look like the idle clock drop
of round 23. The user chose to build keep-warm and declare it. `dotc/keepwarm.py`:
- when a step leaves no admitted or queued work (the driver will wait for the next release), and when an engine is
  created (the driver may wait before the first release), one 32-thread block is launched on its own stream; it
  sleeps 2 us at a time and polls a flag in pinned host memory; the next step changes the flag and it returns.
- it never touches model state or outputs; the per-forward sync in the engine waits for it to return (~0.2 ms
  measured in round 23) only on the first forward after an idle wait.
- safeguards: it stops itself after 2 s (`DOTC_KEEPWARM_MAX_S`, GPU timer), every `make_engine` stops any running
  one first, a garbage-collected engine stops its own, process exit stops it; `DOTC_KEEPWARM=0` turns it off; the
  baseline variant never uses it; the ablation does (same executor), so the ablation still differs only in the
  scheduler. Remaining exposure: after the very last step of a replay it may run up to 2 s while the judge moves on.
- tests: `tests/test_keepwarm.py` (hook order on a simulated sparse trace, dropped-engine finalizer, never on CPU or
  baseline). T4: `tools/check_keepwarm.py` (Colab step 33): 5 sparse Burst traces, keep-warm ON vs OFF vs the
  baseline, exactness, and the leak check.

## Round 26 on the T4 (23 Dec, `results/keepwarm_check*`, `results/random_seed400_kw_t4*`)
Canary PASS, init 65.1 s, keep-warm True. Sparse Burst traces, points ON / OFF: seed 404 17.55 / 11.67, S1 14.35 /
12.98, S2 14.59 / 13.48, B4 16.11 / 16.13, B5 16.59 / 16.38 (mean 15.84 / 14.13), all exact. Seeds 400-404:
40.00/40 (step 32 without it: 38.31). Leak check: sync after the last step 2,000 ms (self-stop), after stop_all
0.48 ms. Kept on by default.
