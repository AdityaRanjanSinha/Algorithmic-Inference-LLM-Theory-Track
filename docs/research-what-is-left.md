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
