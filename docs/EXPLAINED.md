# Everything I built, explained from Day 2

*Written 13 December 2026 for one reader: you. It assumes only what the Day 1 and Day 2 videos covered (attention, logits, greedy argmax, the KV cache, chunked prefill). Every new idea is introduced before it is used. Read it in order. Sections 1 to 4 are the ideas; Sections 5 to 9 are what I built; Sections 10 to 12 are what happened on the T4 and what it means; Section 13 is interview practice.*

*Repository: https://github.com/AdityaRanjanSinha/Algorithmic-Inference-LLM-Theory-Track*

---

## Contents

1. What you already know, in five lines
2. Four new ideas you need (cost of a step, scheduling, floating point, p95)
3. The problem, precisely
4. How points are won, and what that forces
5. The big decision: never change the arithmetic
6. The shape of the code (planner, bookkeeper, executor)
7. The baseline, and why it is slow
8. Mechanism 1: the two-clock scheduler
9. Mechanism 2: prefix reuse
10. How I tested it without a GPU
11. The T4 runs, the bug, and the Colab mistake
12. Results, and what they mean
12b. Round 3: CUDA graphs and re-tuning
13. Interview practice
14. Glossary

---

## 1. What you already know, in five lines

- A language model reads tokens and, at the last position, outputs one score per vocabulary word: the **logits**.
- **Greedy decoding** picks the highest logit (`argmax`). Ties go to the lowest token id, which `torch.argmax` already does.
- Generating is a loop: pick a token, append it, run the model again.
- The **KV cache** stores the keys and values of tokens already read, so each new token only needs one small forward pass (a **decode**).
- **Prefill** is reading the prompt. With **chunked prefill** we read it in pieces of 128 tokens, each piece using the cache of the pieces before it.

Everything below builds on these five lines.

---

## 2. Four new ideas you need

### 2.1 What one step costs

Each forward pass (one decode, or one 128-token chunk) takes time. On the T4 we **measured**:

| Work | Time |
|---|---|
| one decode (1 new token for 1 request) | about 34 ms |
| one prefill chunk (128 prompt tokens) | about 33 ms |

Surprising, right? 128 tokens cost the same as 1. That tells us the GPU is not the bottleneck: most of the 34 ms is **Python and the CPU telling the GPU what to do** (launching hundreds of small GPU jobs, one per layer operation). The GPU finishes its math quickly and waits. Keep this in mind; it explains a bug later (Section 11).

### 2.2 Scheduling

Only one forward pass runs at a time. If eight users are being served, someone must decide, every moment, **whose** work runs next: "decode user 3" or "read the next chunk of user 7's prompt". That decision rule is the **scheduler**. Different rules give different waiting times to different users, even though the total work is the same.

Restaurant picture: one chef, many tables. Reading a new table's long order (prefill) makes the tables already eating wait for their next dish (decode). Serving the eating tables first makes the new table wait for its first dish. That tension is the "two clocks" in the problem's name.

### 2.3 Floating point: why "the same maths" can give different answers

Computers store numbers with limited precision. FP16 (what the model uses) keeps only about 3 decimal digits. Because of rounding, **the order in which you add numbers changes the result**:

```
(0.1 + 0.2) + 0.3 = 0.6000000000000001
0.1 + (0.2 + 0.3) = 0.6
```

A matrix multiplication adds thousands of numbers. The GPU library chooses *how* to split and order those additions based on the **shape** of the matrices. So multiplying one row alone, and multiplying the same row as part of a batch of 8 rows, can round differently in the last digit.

Usually that tiny difference does not matter. But if the top two logits are almost equal, it can flip the argmax. Then the model has a different text to continue, and **every later token differs**. This property, "a row gives bit-identical results alone or in a batch", is called **batch invariance**, and in general GPUs do not have it.

### 2.4 p95 and "the unluckiest user"

Sort a list of waiting times and take the value 95% of the way up: that is the **95th percentile (p95)**. The rules use "nearest rank": position `ceil(0.95 × n)`. With 12 requests that is position 12, which is the **maximum**. With 4 values, also the maximum. So in this hackathon "p95" really means **the worst case**. We optimise the unluckiest user, not the average one.

---

## 3. The problem, precisely

You write `submission.py` with a function `make_engine(context, variant)`. It returns an object with a method `step(arrivals, emit)`. The judges' program calls `step` again and again:

- `arrivals` = new requests since the last call (often empty). Each has an id, an arrival time, `prompt_ids` (1 to 768 tokens) and `output_tokens` (1 to 64).
- Inside `step` your engine does some GPU work, and every time a token is ready it calls `emit(request_id, token)`.
- Rules: exactly `output_tokens` tokens per request (keep going even past the end-of-text token); at most 8 tokens per request per `step` call; at most 8 requests active at once (others wait in a queue).

Two benchmarks:

- **Burst**: a dozen requests arrive in waves. Scored on p95 **time to first token (TTFT)** = first token time − arrival time.
- **Streaming Pressure**: four "steady" streams start at time 0. As soon as one of them has produced 4 tokens, eight long prompts (768 tokens) arrive. Scored on p95 of each steady stream's **worst gap** (longest pause between two of its consecutive tokens).

The engine is never told which streams are "steady". It must not guess from request ids.

---

## 4. How points are won, and what that forces

| Part | Points |
|---|---|
| Exact output (every token equals the oracle's) | 30 |
| Burst TTFT | 20 |
| Pressure worst gap | 20 |
| Report and reproducibility | 20 |
| Live check with the judges | 10 |

The **oracle** is the judges' reference: it runs each request **alone**, reads the prompt in 128-token chunks, then decodes one token at a time with greedy argmax.

Latency points per trace: `20 × min(1, baseline / (2 × ours))`.

- As fast as the baseline → 10 of 20.
- Twice as fast → 20 of 20 (and nothing extra for faster).

Three rules that shape everything:

1. **A trace earns latency points only if every token is exact in all 3 runs.** One flipped token throws away that trace's latency points.
2. **Guards**: our total time (makespan) must stay within 125% of the baseline's; on Pressure our TTFT too. You cannot win one clock by starving everything else.
3. **The engine may not know which requests are steady** or read future arrivals.

Rule 1 is the most important sentence in this document. It is why every design decision starts from exactness.

---

## 5. The big decision: never change the arithmetic

Put Sections 2.3 and 4 together:

- The oracle computes each request alone, chunks of 128, single-token decodes.
- If my engine computes **anything** with a different shape (batching 8 requests, chunks of 64, verifying 4 tokens at once), the rounding can differ, an argmax can flip, and I lose that trace's latency points.

So I chose: **every forward pass my engine runs is one the oracle also runs.** One request per pass. Same chunk boundaries (0–128, 128–256, …). Single-token decodes. Then the numbers are identical **by construction**, not by luck.

What is left to improve, then? Two things that do not touch the arithmetic:

1. **When** each pass runs (the scheduler) → Section 8.
2. **Not repeating** a pass whose result we already have (prefix reuse) → Section 9.

What I gave up, and why, so you can say it in an interview:

| Idea | Why it is fast | Why I did not use it |
|---|---|---|
| Batching (8 decodes in one pass) | 8 rows cost about the same as 1 | Different shape → different rounding (we later measured this on the T4, Section 11) |
| Other chunk sizes | Smoother pauses | Different shape → different rounding |
| Speculative decoding (small 0.5B model guesses, big model checks several tokens at once) | Fewer big-model passes | Checking k tokens at once is a different shape from k single passes |
| `torch.compile`, whole-model CUDA graphs | Less CPU overhead | May choose or fuse different GPU kernels. (Round 3 adds a careful *piecewise* version that keeps attention untouched and proves itself bit for bit; see Section 12b.) |

---

## 6. The shape of the code

The container I worked in had **no GPU** and could not download Qwen. So I split the engine into three parts that only talk through a small interface:

```
dotc/policy.py     PLANNER     decides WHAT to run next: "decode s2", "prefill a chunk of p5"
dotc/engine.py     BOOKKEEPER  keeps track of every request, enforces the rules, calls emit()
executor           RUNNER      actually runs it:
                                 dotc/model_ops.py  RealExecutor = Qwen on the GPU
                                 dotc/sim.py        SimExecutor  = a stopwatch-only fake
```

Why this matters: the planner and the bookkeeper do not know which runner they talk to. So I could run **the exact same scheduling code**:

- with a **simulator** (`SimExecutor`): no model at all; each "decode" just advances a fake clock by, say, 34 ms. This runs a whole trace in milliseconds, so I could try many scheduler ideas on hundreds of traces;
- with a **small random Qwen-shaped model on the CPU**, to check exactness;
- with the **real Qwen on the T4**, which only you could run.

### 6.1 One `step`, in plain code

This is the heart of `dotc/engine.py` (simplified):

```python
def step(self, arrivals, emit):
    add the arrivals to the waiting queue
    admit()                                  # move waiting requests in, oldest first, until 8 are active
    for kind, request, reason in self.policy.plan(self):   # ask the planner, one action at a time
        if kind == "prefill":
            self._prefill(request)           # run one 128-token chunk (or reuse it, Section 9)
        else:
            self._decode(request)            # run one decode, emit the token
        admit()                              # a request may have just finished: let the next one in
    drop finished requests
```

The planner is a Python **generator**: it hands out one action, waits until the engine has run it, then looks at the fresh state and hands out the next. Every action carries a **reason** string ("gap clock: protected stream", "slot clock: …"). The engine writes these into a timestamped **decision trace**, which is your evidence in the live check.

### 6.2 The only code that touches the model

`dotc/model_ops.py` has exactly two model calls, written the way the oracle would:

```python
out = model(input_ids=chunk_of_up_to_128_tokens, past_key_values=cache, use_cache=True)   # prefill
out = model(input_ids=last_token, past_key_values=cache, use_cache=True)                  # decode
next_token = out.logits[:, -1, :].argmax(dim=-1)
```

It also times each call and keeps a running average, so the planner knows roughly how long a decode and a chunk take **on this machine** (Section 8 uses that).

---

## 7. The baseline, and why it is slow

The rules describe a reference engine. Each step:

1. decode one token for **every** request that is already decoding;
2. then run **one** 128-token chunk for the oldest request still reading its prompt.

Oldest first, at most 8 active. I wrote it as `BaselinePolicy` (about 10 lines).

Why it is slow on Burst (real T4 numbers: worst TTFT about 8 seconds, even though a 512-token prompt is only 4 chunks ≈ 0.14 s):

1. **Prompts crawl.** Each step does up to 8 decodes (8 × 34 ms) but only one chunk. A 4-chunk prompt needs 4 steps ≈ 1.2 s.
2. **The queue waits for a free slot.** Requests 9 to 12 cannot start until one of the first 8 has produced all 24 tokens. Because the baseline gives everyone one token per step, **everyone finishes at about the same late time**. The first slot frees very late, so the queued requests' TTFT is huge.

Why Pressure has big gaps: once the long prompts start decoding too, each step contains up to 8 decodes plus a chunk, and a steady stream waits for all of them between its tokens.

---

## 8. Mechanism 1: the two-clock scheduler (`dotc/policy.py`)

This is "the" mechanism: the `ablation` variant swaps it for the baseline policy and keeps everything else, so the comparison measures the scheduler alone.

### 8.1 The rule, step by step

Each step does these stages in order:

| Stage | Name | What it does | Why |
|---|---|---|---|
| 0 | Free work | Hand out anything that costs ~0 GPU time (reused prefixes, copied tokens, Section 9) | It turns straight into first tokens |
| 1 | Gap clock | One decode for every **protected** stream, the one that has waited longest first | Running streams keep a steady rhythm |
| 2 | Starvation guard | Any other stream about to wait too long gets a decode | Nobody is forgotten |
| 3 | TTFT clock | Prefill chunks for the oldest new request: at least 1 per step, more only if the budget allows | New requests make progress every step |
| 4 | Slot clock | If requests are queued because all 8 slots are full: decode the active request with the **fewest tokens left** | It finishes sooner, frees a slot, the queued request can start |
| 5 | Others | Remaining streams, while the budget allows | Use leftover time |

### 8.2 The budget G

How much extra work may a step do before a running stream has waited "too long"?

> **G = (time for one decode of every protected stream) + (time for one chunk)**

In words: *no protected stream should wait longer than one round of its peers plus one prefill chunk.* The times come from the running averages measured in `model_ops.py`, so G adapts to the machine automatically.

### 8.3 Who is "protected"?

A decoding stream is protected if:

- it was **already streaming before every waiting newcomer arrived** ("established"), **or**
- it **arrived no later than** an established stream (so nobody is treated worse than someone who came after them).

On Pressure, the four steady streams are streaming long before the long prompts arrive, so they are protected, and the long prompts' decodes fill spare time. The engine never sees the "steady" label: it only uses arrival times and first-token times it observed itself, which the rules explicitly allow.

### 8.4 How I found this rule (the research story)

I did not guess it. I wrote the simulator, a generator of **random traces** inside the official limits (1 to 24 requests, prompts 1 to 768 tokens, repeats and shared prefixes, irregular arrivals), and the official scoring formula with the guards. Then I tried versions:

| Version | Idea | Result in the simulator |
|---|---|---|
| v1 | budget + slot clock, every stream treated the same | Burst better, Pressure **not** better than baseline |
| v2 | + protect established streams | Public pair: Burst 20/20, Pressure 13/20 |
| v3 | random traces revealed **bug 1**: at the very start of Pressure, stream s0 had its first token while s1–s3 were still prefilling. s0 was not yet "established", so it waited 3 chunks: a 204 ms gap, **worse than baseline** | Fix: when nobody is protected, other streams keep exactly the baseline's rhythm |
| v4 | **bug 2**: in one random trace a steady stream had a 768-token prompt. It started streaming *after* the long prompts arrived, so it was treated as a newcomer and **waited 1.76 seconds** between tokens | Fix: "arrived no later than an established stream" is protected too |
| final | + the first chunk after a guard decode must also fit the budget | 26.5 of 40 latency points vs baseline 20, on 120 random traces |

Lesson worth saying in an interview: v2 looked best on the public traces, but random traces showed it was fragile. I chose robustness over the public-trace score.

What each part is worth (simulator, 120 random traces, latency points out of 40):

| Variant | Points |
|---|---|
| optimized | 26.5 |
| without "protected" (seniority) | 21.9 |
| without prefix reuse | 24.3 |
| without slot clock | 25.7 |
| 2 chunks per budget instead of 1 | 24.6 (Burst up, Pressure down: the two-clock trade-off itself) |

---

## 9. Mechanism 2: prefix reuse (`dotc/engine.py`)

### 9.1 The observation

In the public traces some prompts repeat. Burst request b8 has exactly the same prompt as b0, b10 the same as b2; b9's 256 tokens are the first 256 of b1's 512; b11's 128 are the first 128 of b3's. In Pressure, each long prompt begins with one steady stream's 128-token prompt. The rules say hidden traces may have "repeated prompts, shared prefixes, near matches".

### 9.2 What the engine does

- After every chunk it remembers: "these first N prompt tokens → this request's cache, and the argmax after them".
- A new request looks for the **longest remembered state** it can use: its whole prompt, or a prefix that ends on a 128 boundary. It **copies** that part of the cache instead of computing it. If the whole prompt matches, its first token is already known: TTFT ≈ 0.
- If the prompt is **identical** to an earlier one, it copies that request's **output tokens** too (greedy decoding is deterministic: same input, same output). If it needs more tokens than the earlier request produced, it continues from the earlier request's final cache.

### 9.3 Why this is still exact

You know from Day 2 that the KV of old tokens never changes, because a token only looks at tokens before it. In the code, the cache grows with `torch.cat` (glue new values to the end); it never edits old values. So:

1. The first N positions of any request's cache are forever the KV of its first N tokens.
2. I only share prefixes that end on a **128 boundary**, so they were computed with exactly the chunks the new request would have used itself. Same inputs, same shapes, same numbers.
3. A near match that differs in the middle of a chunk reuses only the whole chunks before the difference.

On the public Burst trace this saves 8 of 30 chunks and 46 of 276 decodes (48 tokens copied).

---

## 10. How I tested it without a GPU

### 10.1 The oracle

`dotc/oracle.py` is a separate, plain implementation of the judges' oracle (each request alone, chunks of 128, greedy). I wrote it independently of the engine on purpose: two different pieces of code agreeing is evidence; one piece of code agreeing with itself is not.

### 10.2 Exactness tests (`tests/`)

A tiny Qwen-shaped model with **random weights** (same structure: grouped-query attention, RoPE, etc., just small) runs on the CPU. The tests compare every token of the engine with the oracle on random traces with: repeated prompts, shared prefixes, prompts of 1, 127, 128, 129 tokens, 1-token outputs, more than 8 requests. Result: **1,449 of 1,449** request outputs identical across 30 traces × 3 variants, plus 10 of 10 with the real 1.5B layer sizes.

### 10.3 Two times my own tests could have fooled me

- **A test that could not fail.** At first the random model printed the same token again and again (its weights were too small, so all logits were nearly equal). "Exact" was then trivially true. I made the weights larger so outputs vary, and reran everything. Always check that a test *can* fail.
- **Proof that it can fail: the mutation test.** I broke prefix reuse on purpose (dropped one cached position) and checked the tests catch it. They do.

### 10.4 Contract checks

My practice driver (`bench/driver.py`) follows the brief's rules (arrival order, the Pressure trigger, timestamps inside `emit`) and raises an error on any rule break: unknown request, too many tokens, more than 8 per step, non-integer token.

### 10.5 Was the simulator trustworthy?

I timed the real engine on the CPU, gave the measured costs to the simulator, and compared. Predictions were within about 3% (for example Burst worst TTFT 73.6 ms predicted vs 72.5 ms measured).

### 10.6 Something the CPU could not tell me

On the CPU, even batching and 64-token chunks gave identical tokens. The CPU's maths happens to be batch-invariant here. So **CPU tests cannot decide whether batching is safe on a GPU**. That is why I wrote `tools/probe_batch_invariance.py` for the T4.

---

## 11. The T4 runs, the bug, and the Colab mistake

### 11.1 First run (old code)

You ran the notebook. All 18 runs (3 variants × 2 workloads × 3 trials) were **exact**. Optimized beat the baseline on both clocks.

But the counters showed something odd: on Burst the optimized engine took about **3,200 steps** per run, against 60 for the baseline.

### 11.2 The bug it revealed

Remember Section 2.1: on the T4 a decode (34.5 ms) costs slightly **more** than a chunk (33.7 ms). My simulator had always assumed decodes were cheaper. In stage 5 of the scheduler, when there were no protected streams, the budget was "one chunk". A decode never fitted inside one chunk, so the step did **nothing** and returned. The driver called `step` again, which did nothing again, and so on, until a starvation guard fired. Thousands of empty steps: wasted time, and a fragile design.

**Fix** (one rule): *if a step has not run any forward pass yet, it always runs one decode.* After the fix the simulator, calibrated with your T4 timings, went from 26.0 to 26.7 of 40.

This is a great report story: a real measurement on the real hardware exposed an assumption the simulator had baked in.

### 11.3 My mistake in the Colab instructions

I told you to rerun notebook cells 2 and 6. Cell 2 uses `git clone`, which **does nothing if the folder already exists**. So your second run quietly used the old code again. The `git pull` you did afterwards proved it (it fetched the fix only then). The fix was `git pull`, after moving the old result files out of the way. Lesson: after changing code, check the version you are running (`git log --oneline -1`) before trusting the results.

### 11.4 The batching probe

- For every linear layer of Qwen, multiplying 1 row alone vs. inside 8 or 128 rows: **never bit-identical** on the T4.
- Yet a batched greedy run of 8 public prompts × 24 tokens matched the oracle on all 8.

Meaning: batching does change the arithmetic (so it is not exact by construction), but flips are rare on this text. It is a measured risk, and with 30 points plus the latency gate at stake, I kept one request per forward.

---

## 12. Results, and what they mean
12b. Round 3: CUDA graphs and re-tuning

Final run, fixed code, Colab T4, medians of 3 (file `results/practice.json`):

| Public trace | Baseline | Ablation (scheduler off) | Optimized |
|---|---|---|---|
| Exact, worst of 3 runs | 1.000 | 1.000 | 1.000 |
| Burst p95 TTFT | 8.08 s | 6.61 s | **4.47 s** |
| Burst makespan | 11.28 s | 9.35 s | 9.43 s |
| Pressure p95 worst gap | 374 ms | 353 ms | **294 ms** |
| Pressure p95 TTFT | 11.86 s | 11.56 s | 9.98 s |
| Pressure makespan | 13.20 s | 13.32 s | 13.06 s |
| Peak GPU memory | ~3.1 GB | ~3.2–3.4 GB | ~3.2–3.4 GB |

How to read it:

- **Burst**: 8.08 / 4.47 = 1.81× faster → about **18.1 of 20** points on this trace.
- **Pressure**: 374 / 294 = 1.27× better → about **12.7 of 20**.
- **Ablation vs optimized**: the ablation keeps prefix reuse but drops the scheduler. Its Burst TTFT (6.61 s) is much worse than optimized (4.47 s), so the scheduler is doing most of the work. Reuse alone helps a little (8.08 → 6.61 s).
- **Makespan** stays below the baseline's: we moved work around, we did not add any.
- **Memory** is slightly higher with reuse (we keep finished requests' caches to copy from) and far below the T4's 15 GB.
- **Run-to-run noise**: the baseline's worst gap was 397 ms in one run and 374 ms in another. Real hardware jitters; that is why the rules use the median of 3.

### Honest limits (say these before the judges do)

1. **Pressure cannot reach 2× without batching.** Between two tokens of a steady stream, the GPU must also run the other streams' decodes and at least one chunk. Scheduling moves work; it cannot shrink it.
2. **Prefix reuse only helps when prompts repeat.** On all-different prompts, the gain is the scheduler's alone.
3. **The oracle's exact call style is inferred** (default arguments, all-position logits). Every run matched our oracle on the T4; if the official Qwen canary ever disagrees, `dotc/model_ops.py` is the one place to change.
4. **Hidden traces differ** from the public ones. The 120 random traces in the simulator are my evidence that the gains are not tuned to the public pair.

---

## 12b. Round 3: CUDA graphs and re-tuning (15 Dec)

**What the T4 told us.** One decode (1 token) took 33.9 ms and one 128-token chunk took 33.4 ms. If the GPU's arithmetic were the bottleneck, 128 tokens would cost far more than 1. So most of the 33 ms is the *CPU* telling the GPU what to do: Python walks 28 layers, and each layer launches about 18 small GPU kernels (matrix multiply, add, normalise...). That is roughly 500 launches per token, each costing tens of microseconds of CPU time.

**What a CUDA graph is.** Record the list of kernel launches once ("capture"), then replay the whole list with one command. Same kernels, same inputs, same order, so the same numbers, but the CPU cost is gone.

```
plain:   CPU: launch, launch, launch, ... (x500)      GPU: waits between them
graph:   CPU: replay(segment) (x29)                   GPU: runs back to back
```

**Why "piecewise".** A graph needs every tensor to keep the same shape and memory address every replay. The KV cache grows by one row each step, so attention (which reads the cache) cannot live inside a graph without a fixed-size cache, and a fixed-size cache could change which attention kernel PyTorch picks, which could change the rounding (Section 2.3). So I cut each layer at attention:

```
[embed + layer0 part 1] -> attention 0 -> [layer0 part 2 + layer1 part 1] -> attention 1 -> ... -> [last part + norm + lm_head + argmax]
   graph                   normal code      graph                              normal code         graph
```

The graphs hold everything except attention (projections, MLP, norms, the final argmax). Attention runs exactly as transformers runs it, on the same growing cache. 29 graphs for 1-token decodes and 29 for 128-token chunks.

**How I know it is exact.** It is not exact by assumption, so the engine checks: when it starts, it runs prompts of 128, 256 and 300 tokens chunk by chunk, plus 4 decodes each, both ways, and compares every logit and every cache entry bit for bit. If anything differs, graphs are switched off for that shape and the engine uses the plain path (slower, never wrong). On CPU the segmented forward matched transformers bit for bit in fp32 and bf16, a test plants a deliberate difference to prove the check catches it, and the stress test went 1,932/1,932 exact. The T4 check (notebook step 5b) is the real proof.

**Item 2, "cut Python overhead".** The graphs are the overhead cut: they remove the per-layer Python and kernel launches. I also considered a preallocated KV cache and rejected it: same strides problem as above, it risks the rounding. The scheduler's own Python costs about 15 µs per step, nothing next to 33 ms.

**Item 3, re-tuning.** `bench/tune.py` tried 36 settings of the scheduler on 120 random traces under three cost models (T4 without graphs, and two guesses for T4 with graphs). One change helped under all three: a stream that is running alone may wait 1.5 decode-times instead of 1.0 before the starvation guard forces its decode (`junior_alone_factor`), which lets prefill chunks for newcomers land sooner. Mean score went from 26.16 to 26.57 of 40.

**Interview line:** "The calibration showed the T4 was launch-bound, so I used CUDA graphs but kept attention outside them so the arithmetic could not change, and made the engine prove bitwise equality at start-up before trusting them."

---

**Round 4: the start-up gap.** Testing on 20 random traces on the T4 scored 34.6 of 40, all exact. The weakest traces were Pressure traces where all 5 requests arrive at the same instant. The first stream to finish prefill got its first token, then waited while the other four prefilled, so its gap was two chunks plus several decodes. The fix is about ordering. Requests that arrive together (within 50 ms) are a group. I run all their prefill chunks except the last one first, then the last chunks, so they all start streaming at about the same time. The total prefill work is the same, so the last first token comes no later. The simulator says +1.1 points on those 20 traces.

```
before:  [s0 chunk][s0 last] s0 token ... [s1 chunk][s1 chunk][s1 last] ... s0 waits
after:   [s0 chunk][s1 chunk][s1 chunk] ... [s0 last][s1 last][s2 last] -> all stream together
```

---

## 13. Interview practice

Try answering each aloud before reading the answer.

**Q: In one sentence, what did you build?**
An inference engine for Qwen2.5-1.5B that keeps every token identical to the reference by running exactly the same forward passes, and wins time only by smarter scheduling and by reusing work for repeated prompt prefixes.

**Q: Why not batch, when batching is the standard way to serve faster?**
Batching changes matrix shapes, and on a GPU that changes rounding. With greedy decoding one flipped token changes the rest of the output, and the rules zero a trace's latency points for a single wrong token. We measured on the T4 that batched rows are not bit-identical to single rows.

**Q: Show me one decision in your code and evidence of its effect.**
`TwoClockPolicy.plan` in `dotc/policy.py`, stage 4, the slot clock. In the decision trace (`decision_trace.burst.optimized` in `results/practice.json`; the ablation's is next to it) look for commits with reason "slot clock: finish shortest-remaining to free a slot", followed by an "admit" of a queued request. That is why queued Burst requests start early: p95 TTFT 4.47 s vs 6.61 s in the ablation, which has the same reuse but not the scheduler.

**Q: How do you know prefix reuse is exact?**
The cache only grows by appending, so old positions never change; we only share prefixes that end on a 128-token boundary, which were computed with exactly the chunks the new request would use; and every token of every run was checked against an independent oracle, plus a mutation test proves the check can fail.

**Q: Isn't "protecting" streams the same as guessing which are steady?**
No. The engine never sees labels or ids. It protects streams that were already running before the current newcomers arrived, using only arrival times and its own observed first-token times, which the rules allow. It is a standard fairness idea: established flows keep their rhythm, newcomers use spare capacity, and nobody is treated worse than a later arrival.

**Q: What surprised you?**
Three things: on the T4 a 128-token chunk costs the same as a 1-token decode, so the GPU is mostly waiting on the CPU; that difference broke an assumption in my scheduler (the empty-steps bug); and CPU tests showed no batching problem at all, so the GPU probe was necessary.

**Q: What would you do next?**
Cut the CPU overhead per forward pass (that is where the 34 ms goes), and investigate whether a batched decode can be made provably identical for these shapes; that is the only route to 2× on Pressure.

**Q: How did you choose your parameters without overfitting to the public traces?**
I compared variants on 120 random traces inside the official limits, under three different cost assumptions, with the real scoring formula and guards, and kept the version that was best overall, even though another version scored higher on the public pair.

---

## 14. Glossary

- **Ablation**: the same system with one mechanism switched off, to measure what that mechanism is worth.
- **Admission**: letting a waiting request become one of the (at most 8) active ones.
- **Batch invariance**: a row gives bit-identical results alone or in a batch. GPUs generally do not guarantee it.
- **Chunk**: a 128-token piece of a prompt, read in one forward pass.
- **Decision trace**: the engine's timestamped log of what it did and why.
- **Decode**: one forward pass that produces one more token for one request.
- **Exact**: every token equals the oracle's token.
- **Gap**: time between two consecutive tokens of one stream.
- **Generator** (Python): a function that hands out values one at a time with `yield`, pausing in between.
- **Guard**: a rule that cancels latency points if makespan (or Pressure TTFT) exceeds 125% of the baseline's.
- **Makespan**: time from the first arrival to the last token of a trace.
- **Oracle**: the judges' reference outputs: each request alone, 128-token chunks, greedy.
- **p95 (nearest rank)**: sorted value at position ceil(0.95 × n); for small n it is the maximum.
- **Prefill**: reading the prompt into the KV cache.
- **Prefix reuse**: copying the cached KV of a shared prompt start instead of recomputing it.
- **Protected stream**: a decoding request that was established before the current newcomers arrived, or arrived no later than one that was.
- **Simulator**: the same engine and scheduler running on a fake clock with a cost model instead of the model.
- **Slot**: one of the 8 places for an active request.
- **TTFT**: time to first token = first token time − arrival time.
