# Drafts on Two Clocks: exact-output scheduling and execution on one T4

Submission for the IICPC "Algorithmic Inference & LLM Theory" track. Target: Qwen/Qwen2.5-1.5B (FP16) on one Colab T4.
The report is `report.pdf`; the raw public run is `results/practice.json`.

## Results (public pair, Colab T4, medians of 3 replays, all 18 runs exact)

| | Baseline | Ablation | Optimized |
|---|---|---|---|
| Burst p95 time to first token | 8,287.8 ms | 1,573.1 ms | **1,371.8 ms (6.04x)** |
| Pressure p95 worst gap | 379.6 ms | 90.4 ms | **78.4 ms (4.84x)** |
| Pressure p95 time to first token | 12,070 ms | 2,895 ms | 2,747 ms |
| Makespan, Burst / Pressure | 11,549 / 13,453 ms | 2,346 / 3,555 ms | 2,273 / 3,461 ms |
| Peak allocated MiB, Burst / Pressure | 3,075 / 3,106 | 7,990 / 8,218 | 8,043 / 8,224 |

Beyond the public pair (all exact): 27 stricter edge-case traces (`bench/strict.py`): Burst 18.70/20, Pressure 20.00/20
(`results/strict_final_t4*`); random traces from seeds never used for tuning, 500-504: 40.00/40 latency points
(`results/random_seed500_t4*`).

## Run from a clean checkout (Colab T4)

In Colab: Runtime → Change runtime type → T4 GPU. Then, from a terminal (in a notebook cell, put `!` before each
command and use `%cd` instead of `cd`):

```bash
git clone https://github.com/AdityaRanjanSinha/Algorithmic-Inference-LLM-Theory-Track.git
cd Algorithmic-Inference-LLM-Theory-Track
python bench/setup_t4.py
python bench/run_practice.py --out results/practice.json
```

The run downloads Qwen2.5-1.5B at the pinned revision and takes about 20-30 minutes. The first `make_engine` call builds
and self-checks the CUDA graphs (63-72 s on our T4 runs, inside the 120 s init limit).

## Reproduce `results/practice.json` (one command, on a Colab T4)

```bash
python bench/setup_t4.py                                   # organisers' pinned environment (once per Colab runtime)
python bench/run_practice.py --out results/practice.json   # the command: writes results/practice.json
```

`run_practice.py` tokenises the public traces itself (same code as `bench/prepare_inputs.py`), then runs baseline,
optimized and ablation, 3 fresh replays each, on Burst and Streaming Pressure, after the brief's warmup. It writes the raw
JSON (`environment`, `workloads.<family>.<variant>.trials[]` with `peak_allocated_mib`, `token_ids`,
`scheduled_arrival_ms`, `commit_ms`) plus the oracle check, medians, engine counters and the decision trace of trial 1
of every variant; `results/practice_log.txt` is the table of medians. The baseline runs before the CUDA graphs are
built, so its peak memory does not include graph memory. `python tools/make_figures.py` draws the figures in
`results/figures/`. `colab_run.ipynb`: steps 1-3 then step 24 reproduce `results/practice.json`;
the other steps are our development probes and are not needed.

## Variants

- `optimized`: our engine + `TwoClockPolicy`.
- `ablation`: the same engine (every execution mechanism below, prefix reuse, keep-warm) driven by the reference
  scheduler (`BaselinePolicy`: FIFO, decode every active stream each round, one prompt chunk per step). It changes one
  mechanism, the scheduler.
- `baseline` (driver only): the brief's target-only baseline, one request per forward, no graphs, no reuse.

## Design

**Exactness rule.** Every request runs exactly the forwards the reference runs for it alone: the same 128-token prompt
chunks and one-token decodes, greedy argmax with lowest id on ties. On the T4, ordinary batching changed 7-9 of 192
outputs and speculative verification 5-8 (`results/exactness_probe.json`), so neither is used. Speed comes only from
running the same arithmetic more cheaply, and from the order of work. Every mechanism that touches arithmetic is
checked bit for bit against plain transformers when the engine starts, and switches itself off if a check fails.

**One step** (`dotc/engine.py` `Engine.step`, `dotc/policy.py` `TwoClockPolicy.plan`):

1. Stop the idle keep-warm kernel if it runs; admit arrived requests in arrival order, up to 8 active.
2. Free work: copy 128-aligned prefix blocks already computed in this replay; a request with an identical prompt copies
   the earlier request's tokens.
3. Gap clock: streams that arrived within 50 ms of the oldest decoding stream are protected; each gets one decode,
   collected into one batched pass.
4. TTFT clock: chunks of the oldest unfinished prompt run while the round still fits the budget G = one protected round
   + one chunk, counting the stream's own next decode (`fits()`).
5. Slot clock: if requests wait behind 8 full slots, finish the request with least work left.
6. Later arrivals decode in the leftover budget (starvation guard) and join the batched pass when one more row is cheap.
7. Run the pass, emit every committed token; if no work is admitted or queued, start keep-warm.

Costs come from an online model seeded at warmup (`dotc/model_ops.py`).

**Cache ownership.** Each request owns a transformers `DynamicCache` and a float32 copy of its keys and values for decode
attention (`dotc/shadow.py`). Prefix blocks are copied into the new request's own cache, within one replay only; both are
freed when the request finishes; nothing survives between timed replays.

**Cheaper exact execution** (switch names in brackets turn each one off):

| Mechanism | File | Effect on the T4 (`results/graph_check_log.txt`) |
|---|---|---|
| Piecewise CUDA graphs for decode and all 128 chunk lengths; attention runs eagerly on the exact-length cache (`DOTC_GRAPHS=0`) | `dotc/graphs.py` | decode 35.9 -> 16.8 ms, chunk 34.6 -> 26.5 ms |
| Merged elementwise kernels that repeat PyTorch's float steps exactly (`DOTC_FUSED=0`) | `dotc/fused.py` | decode -6%, chunk -10% |
| Decode attention on a float32 copy that grows by one token per step (`DOTC_SHADOW=0`) | `dotc/shadow.py` | decode at ~1,024 tokens 22.3 -> 18.5 ms |
| Output head only on the last 16 rows of a final chunk, for the lengths where cuBLAS gives the same bits (`DOTC_HEAD_ROWS=0`) | `dotc/graphs.py` | last chunk 33.0 -> 29.8 ms |
| Exact batched decode: a CUDA kernel that adds in the order cuBLAS's one-row product uses (recovered on the T4 with order-revealing inputs, `dotc/gemv_params.json`), for up to 8 rows (`DOTC_BDECODE=0`) | `dotc/bdecode.py`, `dotc/gemv_cuda.py` | 8 decodes 137.1 -> 41.2 ms |
| Keep-warm, below (`DOTC_KEEPWARM=0`) | `dotc/keepwarm.py` | sparse traces, see below |

**Keep-warm (declared).** After about 1 s without work the T4 drops its clock from about 1590 to 585 MHz, and the next
first token is 26-37% slower (`results/keepwarm_probe*`). When a step leaves no work, the engine launches one 32-thread
kernel that sleeps 2 us at a time and polls a pinned-memory flag; the next step flips the flag and it returns. It
changes the GPU's clock state, never the computation or any model state. It stops itself after 2 s, every
`make_engine` stops a running one (measured 0.48 ms), and the baseline never uses it. Effect on 5 sparse Burst traces:
mean 14.13 -> 15.84 points, seed 404 11.67 -> 17.55 (`results/keepwarm_check*`).

Built, measured exact and switched off by default because they were not faster: several chunks in one forward
(`dotc/multi.py`), own tensor-core prompt kernels (`dotc/tc_gemm.py`, `dotc/tc_fast.py`, `dotc/tc_prefill.py`),
chunks of one prompt in parallel (`dotc/wavefront.py`), pipelined token readback. The research log with every
measurement is `docs/research-what-is-left.md`.

## Files

| Path | What it is |
|---|---|
| `submission.py` | Judge adapter: `make_engine(context, variant)` for `optimized` and `ablation` |
| `dotc/engine.py` | Requests, admission (FIFO, max 8), 8-commits rule, prefix and identical-prompt reuse, counters, decision trace |
| `dotc/policy.py` | `BaselinePolicy` (reference order) and `TwoClockPolicy` (ours) |
| `dotc/model_ops.py` | The only code that calls the model; cost model; start-up self-checks; keep-warm hooks |
| `dotc/graphs.py`, `dotc/fused.py`, `dotc/shadow.py` | CUDA graphs, merged kernels, decode attention copy |
| `dotc/bdecode.py`, `dotc/gemv.py`, `dotc/gemv_cuda.py` | Exact batched decode and its kernels (`gemv_params.json`: recovered cuBLAS order; `gemv_cuda_tune.json`: T4 tuning) |
| `dotc/keepwarm.py` | Idle keep-warm kernel |
| `dotc/oracle.py` | Independent reference: each request alone, 128-token chunks, greedy |
| `dotc/sim.py`, `bench/simulate.py` | Simulator that runs the same engine and policy code on a virtual clock with measured costs |
| `bench/driver.py`, `bench/metrics.py` | Practice driver following the brief (arrival order, Pressure trigger, timestamps in `emit`, contract checks) and metrics |
| `bench/run_practice.py` | The reproduction command |
| `bench/run_strict.py`, `bench/strict.py` | 27 stricter traces, three variants |
| `bench/run_random.py` | Random traces from held-out seeds, official points per trace |
| `bench/live_check.py` | Live check: runs a mini-trace or a supplied trace, prints every timestamp, the counters and what ran inside the worst gap |
| `tools/check_*.py`, `tools/probe_*.py` | T4 checks and probes behind every number in `results/` |
| `tests/` | CPU tests: exactness against the oracle, reuse, adapter contract, canaries, kernels against their CPU models |
| `results/` | Raw T4 outputs and logs; `practice.json` is the public run |

## Tests (CPU, no GPU needed)

```bash
pip install pytest && python -m pytest -q tests      # 89 tests, about 3-7 minutes
python -m tests.stress_cpu --n 30                    # random traces, every output against the oracle
python bench/run_practice.py --cpu-smoke             # the full practice command on a tiny CPU model, ~3 min, writes /tmp
```

## Contributions, reused code and AI assistance

Solo entry by Aditya Ranjan Sinha. I set the goals, chose which ideas to pursue at each decision point and ran every
experiment on the T4. Claude (Anthropic) was used as an AI coding assistant to research ideas and to write the code,
kernels, tests and probes under my direction.
Reused: PyTorch (including its NVRTC compiler), Hugging Face transformers (Qwen2 model code), Triton; the benchmark rules
follow the organisers' brief and `bench/setup_t4.py` installs their pinned environment.
