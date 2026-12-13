# How this engine works, and why: a walkthrough for the interview

*Written 12 December 2026. Read it top to bottom once; then use the "Likely questions" section to rehearse. Every number here comes from a test or a simulation you can rerun; the ones that still need the T4 are marked **[T4]**.*

---

## 1. The problem in one minute

One GPU (a T4) runs one model (Qwen2.5-1.5B). Requests arrive over time. Each needs:

- a **prefill**: the model reads the whole prompt (done in 128-token pieces called **chunks**), which produces the first output token;
- then **decodes**: one forward pass per extra token.

Two clocks are scored:

- **Burst**: time to first token (TTFT) of the unluckiest request (p95 of ~12 values is basically the maximum).
- **Streaming Pressure**: four "steady" streams are running when eight long prompts arrive. Score = the worst pause (gap) between two consecutive tokens of a steady stream.

And one rule beats everything: **every token must equal the oracle's token**, where the oracle runs each request alone, 128-token chunks, greedy argmax. One wrong token in one of three runs throws away that trace's latency points.

Points per trace: `20 × min(1, baseline / (2 × ours))`. Same speed as the baseline = 10 of 20. Twice as fast = 20 of 20, and nothing more for faster. Guards: our makespan (and on Pressure our TTFT) must stay within 125% of the baseline's.

## 2. The first decision: never change the arithmetic

**What I chose:** every forward pass the engine makes is one the oracle also makes for that request: one request, the same chunk boundaries (0–128, 128–256, …), or a single-token decode.

**Why:** a GPU adds numbers in different orders depending on the *shape* of a matrix multiply. Multiply 8 rows at once and row 1 can come out very slightly different from multiplying it alone. In FP16 that "very slightly" can flip an argmax when the top two logits are close, and after one flipped token, everything after it differs. That is the **batch invariance** problem (Thinking Machines' 2025 post "Defeating Nondeterminism in LLM Inference" explains it).

**The alternatives I rejected, and why:**

| Idea | Speed gain | Why not (for now) |
|---|---|---|
| Batch 8 decodes into one forward | Large (decode is memory-bound, 8 rows cost about the same as 1) | Different matrix shapes → possible rounding differences → risk of a flipped token. Not testable here: the risk depends on the T4's kernels. `tools/probe_batch_invariance.py` measures it on the T4 **[T4]**. |
| Different chunk sizes (64, 256) | Smoother gaps | Same problem: a different shape is different arithmetic. |
| Speculative decoding with the 0.5B draft | Fewer target passes | Verifying k tokens in one pass is again a different shape from k single passes. |
| CUDA graphs / torch.compile | Less CPU overhead | Can pick or fuse different kernels. |

So the engine is **exact by construction**: it changes *when* work happens and *avoids repeating* work, never *how* a number is computed. That means the 30 exactness points are protected, and with them the gate on the 40 latency points.

**A surprise worth mentioning:** on the CPU, even batching and 64-token chunks gave identical tokens (I checked 16 requests in two precisions). CPU kernels happen to be batch-invariant here. That is exactly why the risky ideas must be tested on the T4 and not on a laptop.

## 3. The structure: planner, bookkeeper, executor

```
policy.py   (planner)     decides WHAT runs next: "decode request s2", "prefill a chunk of p5"
engine.py   (bookkeeper)  admission, 8-commits rule, prefix reuse, emit(), decision trace
executor                  RUNS it: RealExecutor = the Qwen model on the GPU
                                   SimExecutor  = a cost model on a virtual clock
```

**Why split it like this:** this container has no GPU and could not download Qwen. Because the policy and the bookkeeping do not know which executor they talk to, I could run the *exact same* scheduling code thousands of times in a simulator to choose the design, and test exactness with a small random Qwen-shaped model on the CPU. Only the timing numbers need the T4.

**Was the simulator trustworthy?** I checked it: I timed the real engine on the CPU and fed the measured costs (1.4 ms per decode, 5.1 ms per chunk) into the simulator. Predicted vs measured: Burst p95 TTFT 73.6 vs 72.5 ms (baseline) and 66.6 vs 67.2 ms (optimized); Pressure worst gap 10.8 vs 10.6 and 13.2 vs 12.9 ms. Within about 3%.

## 4. The baseline and where it loses time

The reference engine, each step: decode one token for every decoding request, then one 128-token chunk for the oldest request still in prefill. FIFO admission, at most 8 active.

In the simulator (25 ms per decode, 45 ms per chunk, a guess for the T4), on the public Burst trace the worst TTFT is **6.1 s**. Why so long when a 512-token prompt needs only 4 chunks (~0.2 s)? Because:

1. Prefill only gets one chunk per step, and each step also contains up to 8 decodes. So the prompts crawl.
2. Only 8 requests can be active. Requests 9–12 wait until someone finishes all 24 tokens. With round-robin decoding, *everyone* finishes at about the same late time, so the first free slot appears very late.

## 5. Mechanism 1: the two-clock scheduler (`dotc/policy.py`)

Each step runs these stages in order:

0. **Free work first.** Prefix hits and copied tokens (Section 6) cost almost nothing, so they go out immediately.
1. **Gap clock.** Every *protected* stream gets one decode, longest-waiting first.
2. **Starvation guard.** Any other stream that is about to wait too long gets a decode.
3. **TTFT clock.** Prefill chunks for the oldest newcomer: at least one per step, more only while the time budget allows.
4. **Slot clock.** If requests are queued because all 8 slots are full, spare budget goes to the active request with the fewest tokens left, so it finishes and frees a slot sooner (shortest-remaining-first).
5. **Everything else** (other decoding streams) while the budget allows.

**The budget G** = (time for one decode of every protected stream) + (one chunk). In words: *no protected stream should wait longer than one round of its peers plus one prefill chunk.* The costs are measured online (moving averages of real forward times), so G adapts to the machine.

**Who is "protected"?** A stream that was already streaming before every pending newcomer arrived ("established"), **or** a stream that arrived no later than an established one. In Pressure, the four steady streams are established long before the long prompts arrive, so they are protected and the long prompts' decodes are best-effort. The engine never sees the "steady" label: it only uses arrival times and first-token times it observed itself, which the rules allow.

### How I got to this design (the story to tell)

| Version | Change | Public Burst (of 20) | Public Pressure (of 20) |
|---|---|---|---|
| baseline | (reference) | 10.0 | 10.0 |
| v1 | budget + slot clock, every stream treated the same | 13.7 | 9.9 |
| v2 | + protect established streams (seniority) | 20.0 | 13.2 |
| v3, v4 | fixed two starvation bugs found on random traces (below) | | |
| **final** | + the first chunk after a guard decode must fit the budget | **16.3** | **13.2** |

v2 looked best on the public pair, but it had the two bugs below, which cost far more on some random traces than it gained on the public one. The final version gives up some public Burst points for robustness. On the 120-trace random suite the final version scores 26.5 of 40 (baseline 20).

Two of these steps were bugs the simulator caught that I would not have found by looking at averages:

- **Bug 1 (early starvation):** at the very start of Pressure, s0 had its first token while s1–s3 were still in prefill. s0 counted as "not established", so prefill-first starved it for 3 chunks: a 204 ms gap, worse than the baseline. Fix: when nobody is protected, other streams keep exactly the baseline's rhythm, so this phase can never be worse than the baseline.
- **Bug 2 (long steady prompt):** in a random trace, one steady stream had a 768-token prompt, so it reached decode *after* the delayed requests arrived and was classed as a newcomer. It waited 1.76 s between tokens. Fix: anything that arrived no later than an established stream is protected too. This is also a fairness rule: a request is never treated worse than one that arrived after it.

### What each part is worth (ablations in the simulator, random suite, total of 40)

| Variant | Total | Reading |
|---|---|---|
| optimized | 26.5 | |
| without seniority | 21.9 | seniority is the biggest single idea |
| without prefix reuse | 24.3 | reuse adds ~2 points, mostly on Burst |
| without slot clock | 25.7 | slot clock helps Burst (13.4 → 14.8) but costs a little on Pressure (12.3 → 11.8) |
| 2 chunks per budget | 24.6 | better Burst, clearly worse Pressure: the trade-off the problem is named after |

The ranking holds under three different cost assumptions (CPU-bound 25/45 ms, GPU-bound 16/63 ms, slow 41/52 ms): optimized is best overall each time, at 25.5–26.7 points vs the baseline's 20. Full tables: `results/simulation.txt`.

## 6. Mechanism 2: exact prefix reuse (`dotc/engine.py`)

**Observation:** in the public traces some prompts repeat. Burst request b8 has exactly the same prompt as b0; b10 = b2; b9's 256 tokens are the first 256 of b1; b11's 128 are the first 128 of b3. In Pressure, each long prompt starts with one steady stream's 128-token prompt. The rules say hidden traces may also have "repeated prompts, shared prefixes, near matches".

**What the engine does:**

- After every chunk it remembers "these first N prompt tokens → this request's KV cache, and the argmax at position N".
- A new request looks for the longest remembered state it can use: its whole prompt, or a 128-aligned prefix. It copies those KV positions instead of computing them. If its whole prompt matches, its first token is known immediately (TTFT ≈ 0).
- If the whole prompt is identical to an earlier request's, it simply **copies that request's output tokens** (greedy decoding is deterministic: same input → same output). If it needs more tokens than the earlier one produced, it continues decoding from the earlier request's final cache.

**Why it is exact:**

1. The KV cache in transformers grows by `torch.cat`: it never modifies old values. So the first N positions of a cache are forever the KV of the first N tokens.
2. Only **128-aligned** prefixes are shared. A request's own computation would use the same chunk boundaries, so the copied numbers are the same numbers it would compute.
3. Copying makes a contiguous tensor with the same shape and values, so later forwards see identical inputs.
4. Near matches that diverge mid-chunk reuse only the whole chunks before the divergence.

**Effect on public traces (simulator):** Burst computes 22 chunks instead of 30 and 230 decodes instead of 276 (48 tokens copied). Pressure saves 4 chunks (512 prompt tokens).

**A surprising interaction worth discussing:** on the public Pressure trace, the version *without* reuse once had a slightly better worst gap (179 vs 204 ms). The trace showed why: reuse made long prompts finish prefill sooner, so two of them became overdue for a decode in the same step as a prefill chunk, and three things landed in one steady stream's gap. Making the first chunk after a guard decode respect the budget fixed it (176 ms). It is a nice example of two "good" mechanisms interacting.

## 7. How correctness is tested

- **Oracle** (`dotc/oracle.py`): written separately from the engine, each request alone, 128-token chunks, greedy.
- **Random Qwen-shaped models on CPU** (`tests/`): repeated prompts, shared prefixes, prompts of 1, 127, 128, 129 tokens, 1-token outputs, more than 8 requests, both precisions. Result: **1,449 of 1,449** request outputs identical to the oracle across 30 traces × 3 variants, plus 10 of 10 with the real 1.5B layer shapes.
- **I caught my own test being too easy:** with default initialisation, the tiny random model output the same token over and over, so "exact" was trivially true. I raised the weight scale so outputs vary, and re-ran everything.
- **Mutation test:** I deliberately broke prefix reuse (dropping one cached position). The test catches it. If a test cannot fail, it proves nothing.
- **Contract checks** in the driver: unknown request id, non-int token, too many tokens, more than 8 commits per request per step → error.
- **Kit canary:** ties go to the lowest id and generation continues past EOS: `[5, 2, 0, 7]`.

**What is not proven yet [T4]:** that the T4 in FP16 gives identical tokens. It should, because the engine makes the same calls as the oracle, but `bench/run_practice.py` checks every token of every run against an oracle computed on the same T4, and prints `exact_fraction`.

## 8. Limits (be honest about these in the report)

1. **Pressure is hard to win without batching.** Between two tokens of a steady stream, the GPU must also run the other streams' decodes and at least one prefill chunk. Exact scheduling can only move work around; it cannot shrink it. The simulator predicts about 1.3× better than baseline (≈13 of 20 points), not the 2× needed for full points.
2. **The scheduler's numbers are simulated.** The cost model is a guess until calibrated on the T4 (`colab_run.ipynb` step 9 re-runs the simulator with measured costs).
3. **Oracle details are inferred.** We assume the oracle calls the model with default arguments (all-position logits, no attention mask). If the official Qwen canary disagrees, the single place to change is `dotc/model_ops.py`.
4. **Memory:** finished requests' caches are kept for reuse (≈28 KB per token, ~0.6 GB for 24 requests of 832 tokens), well within the T4's 15 GB. Peak MiB is recorded per run.
5. **Prefix reuse only helps when prompts repeat.** On hidden traces with all-different prompts, the gains come from the scheduler alone (random suite without repeats is part of the 120 traces).

## 9. Likely questions and short answers

- **Why not batch?** One request per forward is what the oracle does, so it is exact by construction. Batching changes matrix shapes and may change rounding. We measured the risk with `tools/probe_batch_invariance.py` **[T4]**.
- **Show one decision in the code and a counter that shows its effect.** `TwoClockPolicy.plan`, stage 4 "slot clock". Counter: in the decision trace, events with reason `slot clock: finish shortest-remaining to free a slot`, followed by an `admit` of a queued request. In Burst that is why the queued requests' TTFT drops from ~6.1 s to ~3.8 s (simulated) **[T4: use the real trace]**.
- **How do you know prefix reuse is exact?** Caches only grow by concatenation; we share only 128-aligned prefixes; the copy is identical; and the tests compare every token with an independent oracle, plus a mutation test proves the comparison can fail.
- **What did the ablation switch off?** The scheduler: `ablation` runs the baseline policy with the same engine and the same prefix reuse, so the difference is the scheduler alone.
- **Is "protected stream" cheating, since steady streams are the scored ones?** The engine never sees the steady label or request ids. It uses only arrival times and its own observed first-token times, which the brief allows ("scheduling based on the actual arrived request's length, observed queue and cache state"). The idea is standard: established flows keep their rhythm, newcomers use spare capacity, and nobody is treated worse than a later arrival.
- **What was your biggest surprise?** Two bugs found only by the random simulator (a starved stream at the start, and a steady stream with a long prompt starved for 1.7 s), and that CPU kernels were batch-invariant, so CPU tests cannot tell you whether batching is safe on a GPU.
- **What would you do next?** If the T4 probe shows batched decode is bitwise equal for some shapes, batch the decodes of protected streams: that is the path to 2× on Pressure.

## 10. Words

- **KV cache**: the stored keys and values of tokens already processed, so they are not recomputed.
- **Prefill / decode**: reading the prompt / producing one more token.
- **Chunk**: a 128-token piece of a prompt, processed in one forward pass.
- **TTFT**: time from a request's arrival to its first token.
- **Gap**: time between two consecutive tokens of one stream.
- **p95 (nearest rank)**: sort the values, take the one at position ceil(0.95 × n). For 4 or 12 values that is the maximum.
- **Makespan**: time from the first arrival to the last token.
- **Ablation**: the same system with one mechanism switched off, to measure what that mechanism is worth.
- **Batch invariance**: getting bit-identical results for a row whether it is computed alone or in a batch.
