# Live technical check: a 5-minute plan (10 points)

The rubric: (1) **fresh run, 5 pts**: run the judges' fixed mini-trace (four short burst requests; four steady streams
followed by two long prompts) with the optimized adapter; full marks when both outputs are exact **and you show the
timestamp records**. (2) **code walkthrough, 5 pts**: point at **one inference decision in the code** (2.5) and
**explain one timestamp or counter** that shows its effect (2.5).

## Before the call (10 minutes earlier)
1. Colab, T4 runtime, run notebook steps 1-3 (GPU check, fresh clone, setup).
2. Run step 8 (`LiveSession()`): it loads Qwen, builds and self-checks the CUDA graphs and warms up once (1-2 min). Then
   `live.run()` once, so you have seen the output. Keep this tab open; do not restart the runtime.
3. Open `dotc/policy.py` on GitHub in a second tab (the walkthrough is easier from a browser than from Colab).

## During the call
**Minute 0-2, fresh run.** Upload their file with the Files pane, then in a new cell:
`live.run('/content/<their file>.json')` (it accepts a list of requests, a burst/pressure dict, or the organisers'
raw text format). It prints, per workload: `exact k/k`, every request's arrival, first commit, TTFT, worst gap and
all commit timestamps (ms from replay start), the counters, and on Pressure what ran inside the worst gap.
Say: "exact 4/4 and 6/6; these are the commit timestamps the driver recorded inside `emit`."

**Minute 2-5, one decision + one timestamp.** Suggested pair (you know it best, and it is new):
- *Decision* (`dotc/policy.py`, `TwoClockPolicy.plan`): the gap clock first gives every protected stream its decode
  (stage 1), then prefill chunks run only while `fits()` says the longest-waiting protected stream still gets its next
  token within the budget G = (one decode per protected stream) + (one chunk) (lines ~146-152). Point at the line
  that adds `own` (that stream's own decode): without it, one extra decode slipped into a round that already had a
  chunk.
- *Timestamp*: in the Pressure output, the "worst steady gap ... what ran in between" list. Read it aloud: "between
  s3's two tokens the engine ran the newcomer's chunk (one 128-token chunk) and one decode of each of the four steady
  streams, nothing else, so the gap is about c + 4d = 30 + 4 x 19 ms."
  On the baseline the same gap holds 4 slower decodes, a chunk, and the newcomers' decodes as they start streaming,
  which is why it grows to ~380 ms.

Backup pairs if they ask for something else:
- *Prefix reuse* (`dotc/engine.py`, `_follow_or_jump`): counter `reused_prompt_tokens` / `copied_tokens` in the
  printed counters, and `prefix_hit` events.
- *Slot clock* (`policy.py` stage 4): Burst commits with reason "slot clock: finish shortest-remaining to free a slot"
  followed by an `admit` of a queued request.
- *Skipped output head* (`dotc/graphs.py`, `run(..., logits=False)`): timing kind `chunk_nf` vs `chunk`;
  `materialized_tokens` counts the rare case where the skipped token was needed later.

## If something goes wrong
- `CUDA graphs: {'decode': False ...}` or any graph error: the engine falls back to the plain forward by itself; it is
  slower but still exact. Say so; it is a designed fallback (self-check in `dotc/graphs.py`).
- Out of GPU memory after running other notebook steps: Runtime -> Restart session, then steps 2 and 8 again.
