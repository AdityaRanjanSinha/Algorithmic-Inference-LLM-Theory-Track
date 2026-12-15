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
