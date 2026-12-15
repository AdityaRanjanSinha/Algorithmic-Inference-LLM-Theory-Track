# Drafts on Two Clocks: a two-clock scheduler with exact prefix reuse

Submission for the IICPC "Algorithmic Inference & LLM Theory" track. Target: Qwen/Qwen2.5-1.5B (FP16) on one Colab T4.

## Reproduce `results/practice.json` (one command, on a Colab T4)

```bash
python bench/setup_t4.py                                   # organisers' pinned environment check
python bench/prepare_inputs.py --out public-inputs.json    # tokenise the public traces
python bench/run_practice.py --inputs public-inputs.json --out results/practice.json
```

The last command runs baseline, optimized and ablation, 3 fresh replays each, on Burst and Streaming Pressure, after the brief's warmup, and writes the raw JSON (`environment`, `workloads.<family>.<variant>.trials[]` with `peak_allocated_mib`, `token_ids`, `scheduled_arrival_ms`, `commit_ms`), plus the oracle outputs, medians, engine counters and one decision trace. `colab_run.ipynb` runs all of it step by step.

## Design in one paragraph

Every forward pass is exactly what the oracle does for a request running alone: one request, one 128-token-aligned prefill chunk or one single-token decode, greedy argmax. So outputs are exact by construction, and all the gains come from **when** work runs and from **not redoing** work:

1. **Two-clock scheduler** (`dotc/policy.py`, `TwoClockPolicy`, the mechanism the ablation switches off). Each step decodes every *protected* stream once (streams that were already running before the current newcomers arrived), then spends a time budget G = (protected decode round + one chunk) on prefill for the oldest newcomer, on finishing the request closest to completion when the queue is full (frees a slot), and on the remaining streams. A starvation guard keeps every stream moving.
2. **Exact prefix reuse** (`dotc/engine.py`). The KV cache of a prompt's first 128·k tokens, and the first token of a whole prompt, are stored when computed. A later request with the same 128-aligned prefix copies the KV instead of recomputing it; a request with an identical prompt copies the earlier request's output tokens (greedy decoding is deterministic) and continues from its cache if it needs more.

3. **Piecewise CUDA graphs** (`dotc/graphs.py`, on for `optimized` and `ablation`, off for `baseline`). On the T4 a forward pass is mostly CPU time launching ~500 small GPU kernels. The graphs replay the same kernels with one launch per layer segment. Attention is left outside the graphs and runs exactly as transformers runs it, on the exact-length cache, so the arithmetic is unchanged. When the engine starts it compares graph and plain outputs bit for bit (prefill chunks and decodes); any difference switches graphs off. `DOTC_GRAPHS=0` switches them off by hand.

## Files

| Path | What it is |
|---|---|
| `submission.py` | Judge adapter: `make_engine(context, variant)`; `optimized` = two-clock + reuse, `ablation` = baseline policy + reuse |
| `dotc/engine.py` | Request bookkeeping, admission (FIFO, max 8), 8-commits rule, prefix and identical-prompt reuse, decision trace |
| `dotc/policy.py` | `BaselinePolicy` (reference) and `TwoClockPolicy` (ours) |
| `dotc/model_ops.py` | The only code that calls the model; online timing estimates; turns CUDA graphs on only if they pass a bitwise self-check |
| `dotc/graphs.py` | Piecewise CUDA graphs: everything except attention is replayed from captured graphs; attention runs normally on the exact-length cache |
| `dotc/oracle.py` | Independent reference: each request alone, 128-token chunks, greedy |
| `dotc/sim.py`, `bench/simulate.py` | Cost-model simulator that runs the same engine and policy code on a virtual clock |
| `bench/driver.py` | Practice driver following the brief (arrival order, pressure trigger, timestamps, contract checks) |
| `bench/run_practice.py` | The reproduction command |
| `bench/run_random.py` | Hidden-trace rehearsal on the GPU: random traces (held-out seeds), baseline vs optimized, official points per trace, simulator comparison |
| `bench/live_check.py` | Prints timestamps and scheduler decisions for a mini-trace or a judge-supplied trace |
| `tools/check_pipeline.py` | T4 check: decode cost with and without the pipelined readback, public traces exact both ways |
| `tools/check_graphs.py` | T4 check: graph self-check, decode/chunk timings with and without graphs, 6 public requests vs the oracle |
| `bench/tune.py` | Grid search of the scheduler's settings on the simulator under three T4 cost models |
| `tools/probe_exactness.py` | Large T4 probe: batched decode and speculative verification vs the oracle on 192 prompts, with near-tie margins |
| `tools/probe_batch_invariance.py` | T4 probe: is batching bitwise exact? (why we do not batch) |
| `tests/` | CPU tests: exactness vs the oracle, reuse, contract, canary, mutation test |
| `docs/research-what-is-left.md` | Where the remaining points are, which published ideas fit an exact engine and which do not |
| `docs/EXPLAINED.md` | Everything explained from first principles (start here) |
| `docs/` | Walkthrough, report notes, Colab steps |

## Tests (CPU, no GPU needed)

```bash
pip install pytest && python -m pytest -q tests      # 15 tests, ~15 s
python -m tests.stress_cpu --n 30                    # 1,449 request outputs vs the oracle, ~1 min
python -m bench.simulate --n 60                      # policy comparison on public + 120 random traces
```
