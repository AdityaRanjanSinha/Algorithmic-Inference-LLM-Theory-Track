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

## 4. Analysis (pick one win and one limit)
- **Win, with a counter:** the decision trace in `results/practice.json` (`decision_trace.burst`) has a reason on each commit. Count `slot clock` decodes and look at when queued requests get `admit`ted. Compare with the baseline, where the first slot frees only after round-robin decoding of all 8. Also `counters`: chunks and decodes computed vs copied (`reused_prompt_tokens`, `copied_tokens`).
- **Limit or surprise (choose):**
  - Pressure gain is capped without batching (explain why: work between two steady tokens).
  - Interaction: prefix reuse made the public Pressure gap worse in one version (204 vs 179 ms) until the guard/budget fix; explain with the trace.
  - Two starvation bugs found on random traces (204 ms and 1,755 ms gaps) and their fixes.
  - CPU kernels were batch-invariant, so CPU tests cannot settle the batching question; T4 probe result from `results/batch_probe.json` **[T4]**.
- Simulator validity: predicted vs measured CPU timings within ~3% (numbers in walkthrough Section 3). After the T4 run, compare the T4 measurements with the calibrated simulator too.

## 5. Contributions
- Say plainly which parts you designed/decided, which code was AI-assisted (this repository was written with an AI coding assistant, Claude, from your direction), and what you verified yourself (you ran it on the T4, read the traces, chose the final configuration).
- Reused code: transformers' Qwen2 model and DynamicCache; the organisers' `prepare_inputs.py`, `setup_t4.py`, public workloads and canary.
