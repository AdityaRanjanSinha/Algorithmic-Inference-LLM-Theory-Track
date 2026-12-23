"""The ONLY place the engine touches the model.

Every call mirrors what the oracle does for a request running alone:
  * prefill: model(input_ids=<one chunk of <=128 prompt tokens>, past_key_values=cache, use_cache=True)
  * decode:  model(input_ids=<the last committed token>, past_key_values=cache, use_cache=True)
  * next token = argmax over the logits of the last position (torch.argmax returns the lowest index
    on ties, which is the rule in the brief).
One request per forward, the same chunk boundaries (0,128,256,...), so the GPU runs the same kernels on
the same shapes as the oracle and produces the same numbers.

Cache sharing: transformers' DynamicCache grows by torch.cat (it never edits old tensors in place), so the
first b positions of any request's cache are exactly the KV of its first b tokens, forever. To reuse a
prefix we copy those b positions into a fresh DynamicCache (clone). The copy has the same values, shape,
dtype and contiguity as a cache built by computing them, so later calls behave identically.
"""
from __future__ import annotations

import time
import time as _time

import os

import torch
from transformers import DynamicCache

from . import bdecode as _bdecode
from . import fused as _fused
from . import keepwarm as _keepwarm
from . import multi as _multi
from . import shadow as _shadow
from .graphs import (SegmentedForward, check_head_rows, check_partial, check_prefill_shadow, check_shadow,
                     self_check)


# Timing estimates are machine properties, not prompt-derived state, so they carry over between engines
# in the same worker (warmup -> timed replays). They only steer the scheduler's budget, never the tokens.
_PRIOR = {"decode": 25.0, "chunk": 45.0, "chunk_nf": 40.0, "multi_base": 8.0, "multi_per_chunk": 22.0,
          "bdecode_base": 14.0, "bdecode_per": 4.0, "bdecode_scale": 1.0}


# Piecewise-graph forwards are built once per model and device (capturing takes a few seconds, done during the
# warmup engine), then shared by every engine in the worker. Like compiled code, they hold no request state.
def get_graphs(model, device, capture):
    _GRAPHS = model.__dict__.setdefault("_dotc_graphs", {})    # stored on the model object itself
    key = (str(device), bool(capture))
    if key not in _GRAPHS:
        t_build, stage_s = _time.time(), {}           # seconds since the build started, after each stage
        # Merged elementwise kernels (dotc/fused.py) first, if Triton is there and every kernel matches eager
        # PyTorch bit for bit; then the whole-forward self-check. Any failure: the unmerged segments.
        fuse, fuse_note = False, "off"
        if capture and _fused.enabled(device):
            try:
                fuse, fuse_note = _fused.check_fused(model, device)
            except Exception as e:
                fuse, fuse_note = False, "error: " + repr(e)[:200]
        # Round 20: chunk lengths whose output head may run on the last 16 rows only (same bits on this GPU)
        head_ok, head_note = set(), "off"
        if capture and os.environ.get("DOTC_HEAD_ROWS", "1") != "0":
            try:
                head_ok = check_head_rows(model, device)
                head_note = f"{len(head_ok)} of 64 lengths (65-128) pass"
            except Exception as e:
                head_note = "error: " + repr(e)[:200]
        head = lambda n: HEAD_ROWS if n in head_ok else 0          # noqa: E731
        seg1 = seg128 = None
        status = {}
        for f in ([True, False] if fuse else [False]):
            try:
                seg1 = SegmentedForward(model, 1, device, capture, fused=f)
                seg128 = SegmentedForward(model, 128, device, capture, fused=f, head_rows=head(128))
                status = self_check(model, device, seg1, seg128)
            except Exception as e:                  # any failure: fall back to the plain forward
                seg1 = seg128 = None
                status = {"decode": False, "chunk": False, "error": repr(e)[:300]}
            if status.get("decode") and status.get("chunk"):
                break
            if f:
                fuse_note = f"whole-forward self-check failed with merged kernels: {status}"
                seg1 = seg128 = None
                torch.cuda.empty_cache()
        status["head_rows"] = bool(seg128 is not None and seg128.head_rows)
        status["head_rows_note"] = head_note
        status["fused"] = bool(seg1 is not None and seg1.fused)
        status["fused_note"] = fuse_note
        stage_s["core"] = round(_time.time() - t_build, 1)
        status["first_graph"], status["first_graph_note"] = False, "off"
        if seg128 is not None and status.get("chunk") and os.environ.get("DOTC_FIRST_GRAPH", "0") != "0":
            # Round 20: a request's first chunk (empty cache) as one graph, attention included (graphs.py
            # capture_first), kept only if the whole self-check passes again with it. Off by default since the
            # T4 measured no gain (results/round20_probe_log.txt); DOTC_FIRST_GRAPH=1 turns it on.
            try:
                seg128.capture_first()
                again = self_check(model, device, None, seg128, seed=1)
                ok = bool(again.get("chunk"))
                note = "ok" if ok else f"self-check failed: {again}"
            except Exception as e:
                ok, note = False, "error: " + repr(e)[:200]
            if not ok:
                seg128.drop_first()
            status["first_graph"], status["first_graph_note"] = ok and seg128.first == "graph", note
        stage_s["first"] = round(_time.time() - t_build, 1)
        status["shadow"], status["shadow_note"] = False, "off"
        if capture and status.get("decode") and _shadow.enabled():
            # Decode attention on a per-request float32 shadow of the cache (dotc/shadow.py), only if a
            # bit-for-bit comparison with the plain transformers decode passes on this machine.
            _shadow.set_budget(shadow_budget_mib(device) * 2 ** 20)
            try:
                ok, note = check_shadow(model, device, seg1)
            except Exception as e:
                ok, note = False, "error: " + repr(e)[:200]
            seg1.shadow = bool(ok)
            status["shadow"], status["shadow_note"] = bool(ok), note
        stage_s["shadow"] = round(_time.time() - t_build, 1)
        mf = None
        status["multi"], status["multi_note"] = False, "off"
        if status.get("chunk") and _multi.enabled():
            mf, status["multi"], status["multi_note"], status["multi_slice"] = build_multi(model, device, seg128)
        if capture and status.get("decode") and status.get("chunk"):
            status["calibration_ms"] = calibrate(model, device, seg1, seg128, mf if status["multi"] else None)
            cal = status["calibration_ms"]
            if status["multi"] and cal.get("multi_6", 0) > 0.95 * 6 * cal["chunk_nf"]:
                # exact but not faster than six single chunks on this machine: keep the single path
                status["multi"] = False
                status["multi_note"] = f"exact but no faster (6 chunks: {cal['multi_6']} ms vs 6 x {cal['chunk_nf']})"
        stage_s["calibrate"] = round(_time.time() - t_build, 1)
        bdecs = {}
        status["bdecode"], status["bdecode_note"] = False, "off"
        if status.get("decode") and _bdecode.enabled():
            # Several streams' decodes in one pass (dotc/bdecode.py), only if each row keeps its single-stream
            # bits on this machine and, on the GPU, the pass is faster than one decode after another.
            pool = torch.cuda.graph_pool_handle() if capture else None
            tf = (lambda bds: time_bdecode(model, device, seg1, bds)) if capture else None
            bdecs, bst = _bdecode.build_bdecode(model, device, seg1, capture, pool=pool, time_fn=tf)
            status.update(bst)
            if bdecs and capture:
                ms = bst["bdecode_ms"]
                lo, hi = min(ms), max(ms)
                per = max(0.5, (ms[hi] - ms[lo]) / max(1, hi - lo))
                _PRIOR["bdecode_per"], _PRIOR["bdecode_base"] = per, max(0.0, ms[lo] - lo * per)
        stage_s["bdecode"] = round(_time.time() - t_build, 1)
        # Partial-chunk graphs last, inside what is left of the start-up time budget (the judge allows 120 s
        # for engine initialisation; lengths not built in time simply use the plain forward, still exact).
        partial = {}
        if capture and status.get("decode") and status.get("chunk") and os.environ.get("DOTC_PARTIAL", "1") != "0":
            partial, pstat = build_partial(model, device, seg1, deadline=t_build + BUILD_DEADLINE_S, head=head)
            status.update(pstat)
        stage_s["partial"] = round(_time.time() - t_build, 1)
        status["prefill_shadow"], status["prefill_shadow_note"] = False, "off"
        if status.get("shadow") and status.get("chunk") and os.environ.get("DOTC_PREFILL_SHADOW", "0") != "0":
            # Round 20: prompt chunks fill the decode shadow (shadow.fill), only if bit-for-bit equal here too.
            # Off by default since the T4 measured no gain; DOTC_PREFILL_SHADOW=1 turns it on.
            segs = {128: seg128, **partial}
            try:
                ok, note = check_prefill_shadow(model, device, segs, seg1)
            except Exception as e:
                ok, note = False, "error: " + repr(e)[:200]
            for sg in segs.values():
                sg.prefill_shadow = bool(ok)
            status["prefill_shadow"], status["prefill_shadow_note"] = bool(ok), note
        if status.get("shadow"):
            _shadow.set_budget(shadow_budget_mib(device) * 2 ** 20)     # what is free after all graphs
            status["shadow_budget_mib"] = round(_shadow._BUDGET["bytes"] / 2 ** 20)
        stage_s["prefill_shadow"] = round(_time.time() - t_build, 1)
        status["build_s"] = stage_s
        _GRAPHS[key] = dict(seg1=seg1 if status.get("decode") else None,
                            seg128=seg128 if status.get("chunk") else None,
                            partial=partial, multi=mf if status["multi"] else None, bdecode=bdecs,
                            status=dict(status, captured=bool(capture)))
    return _GRAPHS[key]


def build_multi(model, device, seg128):
    """The multi-chunk forward (dotc/multi.py), kept only if whole passes match the plain chunk-by-chunk forward
    bit for bit on this machine. Projections whose rows change with the row count run per chunk; if that leaves
    nothing shared (every projection per chunk), there is nothing to gain and the multi path stays off."""
    try:
        bad = _multi.failing_linears(model, device)
        if len(bad) == len(_multi.LINEARS):
            return None, False, "no projection keeps its bits with more rows", bad
        mf = _multi.MultiForward(model, device, fused=seg128.fused, slice_linear=bad)
        ok, note = _multi.check_multi(model, device, mf, lambda st: seg128.finish(st)[1])
        return mf, bool(ok), note, bad
    except Exception as e:
        return None, False, "error: " + repr(e)[:200], []


def calibrate(model, device, seg1, seg128, mf=None, reps=3):
    """Time the graph forwards once at build time (during warmup) and seed the scheduler's cost estimates with
    them, so the very first timed replay already budgets with this GPU's real costs instead of rough guesses.
    Random ids on a scratch cache; nothing here is prompt-derived."""
    import statistics
    import time as _t
    cache = DynamicCache(config=model.config)
    ids = torch.randint(1, model.config.vocab_size, (1, 128), device=device)

    def timed(fn):
        torch.cuda.synchronize()
        t0 = _t.perf_counter()
        fn()
        torch.cuda.synchronize()
        return (_t.perf_counter() - t0) * 1000.0
    nf = [timed(lambda: seg128.run(cache, ids, cache.get_seq_length(), logits=False)) for _ in range(reps)]
    fin = [timed(lambda: seg128.run(cache, ids, cache.get_seq_length())) for _ in range(reps)]
    tok = seg128.tok.clone()
    dec = [timed(lambda: seg1.run(cache, tok, cache.get_seq_length())) for _ in range(3 * reps)]
    out = dict(decode=statistics.median(dec), chunk=statistics.median(fin), chunk_nf=statistics.median(nf))
    if mf is not None:          # a multi pass of P chunks ~ base + P * per_chunk; measured at P = 2 and 6
        t = {}
        for P in (2, 6):
            def one(P=P):
                c = DynamicCache(config=model.config)
                mf.run([(c, ids[0].tolist(), 128 * j) for j in range(P)])
            one()
            t[P] = statistics.median(timed(one) for _ in range(reps))
        per = max(1.0, (t[6] - t[2]) / 4)
        out["multi_per_chunk"], out["multi_base"] = per, max(0.0, t[2] - 2 * per)
        out["multi_2"], out["multi_6"] = t[2], t[6]
    _PRIOR.update({k: v for k, v in out.items() if k in _PRIOR})
    return {k: round(v, 2) for k, v in out.items()}


@torch.inference_mode()
def time_bdecode(model, device, seg1, bds, sizes=(2, 3, 4, 5, 6, 7, 8), reps=5):
    """Build-time timing of batched decode passes (scratch caches of random tokens, released afterwards):
    ({B: ms of one B-stream pass}, ms of one single-stream decode), contexts of ~200 tokens."""
    import statistics
    import time as _t
    vocab = model.config.vocab_size
    g = torch.Generator().manual_seed(11)

    def timed(fn):
        torch.cuda.synchronize()
        t0 = _t.perf_counter()
        fn()
        torch.cuda.synchronize()
        return (_t.perf_counter() - t0) * 1000.0
    nmax = max(b for b in sizes if b in bds) if any(b in bds for b in sizes) else max(bds)
    caches, toks = [], []
    for _ in range(nmax):
        c = DynamicCache(config=model.config)
        ids = torch.randint(1, vocab, (1, 200), generator=g).to(device)
        out = model(input_ids=ids, past_key_values=c, use_cache=True)
        caches.append(out.past_key_values)
        toks.append(out.logits[:, -1:, :].argmax(-1))
    try:
        single = statistics.median(timed(lambda: seg1.run(caches[0], toks[0], caches[0].get_seq_length()))
                                   for _ in range(3 * reps))
        t = {}
        for B in sizes:
            if B not in bds:
                continue
            bds[B].run(caches[:B], toks[:B])
            t[B] = statistics.median(timed(lambda B=B: bds[B].run(caches[:B], toks[:B])) for _ in range(reps))
        # a pass of fewer streams does less work than a larger one, so a slower small size is timing noise
        # (one T4 build measured 7 streams at 66 ms next to 8 streams at 39): take the larger size's time then
        for B in sorted(t, reverse=True):
            bigger = [t[b] for b in t if b > B]
            if bigger:
                t[B] = min(t[B], min(bigger))
        return t, single
    finally:
        for c in caches:
            _shadow.release(c)


HEAD_ROWS = 16                     # output head rows kept where check_head_rows passes (round 20)
BUILD_DEADLINE_S = float(os.environ.get("DOTC_BUILD_DEADLINE_S", "75"))   # stop adding partial graphs after this
PARTIAL_MEM_BUDGET_MIB = 4800      # stop capturing beyond this much extra GPU memory (T4, 18 Dec: 127 lengths = 4869 MiB)
RUNTIME_RESERVE_MIB = 1536         # always leave this much free for the timed replays (KV caches, plain-path fallbacks)


def partial_budget_mib(device) -> float:
    """The partial-graph budget, shrunk if this GPU has less free memory than the Colab T4 we measured on
    (another process, a second model, a smaller card), so the graphs can never use the memory the timed
    replays need. On the Colab T4 (~11.5 GB free at this point) it is simply PARTIAL_MEM_BUDGET_MIB."""
    if not str(device).startswith("cuda"):
        return float(PARTIAL_MEM_BUDGET_MIB)
    free, _ = torch.cuda.mem_get_info()
    return max(0.0, min(float(PARTIAL_MEM_BUDGET_MIB), free / 2 ** 20 - RUNTIME_RESERVE_MIB))


SHADOW_MAX_MIB = 4096              # at most this much for decode-attention shadows (344 KB per cached token)


def shadow_budget_mib(device) -> float:
    """Room for the shadows of running requests: what is free after the graphs, minus the runtime reserve."""
    if not str(device).startswith("cuda"):
        return float(SHADOW_MAX_MIB)
    free, _ = torch.cuda.mem_get_info()
    return max(0.0, min(float(SHADOW_MAX_MIB), free / 2 ** 20 - RUNTIME_RESERVE_MIB))


def build_partial(model, device, seg1, lengths=range(1, 128), deadline=None, head=lambda n: 0):
    """Graphs for the shorter last prefill chunk of a prompt (1..127 tokens), all sharing one memory pool.
    Each length is kept only if check_partial finds it bit-for-bit equal to the plain forward; any failure,
    or running past the memory budget, leaves the remaining lengths on the plain forward."""
    import time as _t
    t0, partial, failed = _t.time(), {}, []
    m0 = torch.cuda.memory_allocated() if str(device).startswith("cuda") else 0
    budget = partial_budget_mib(device)
    pool = torch.cuda.graph_pool_handle() if str(device).startswith("cuda") else None
    base = None
    for n in lengths:
        if budget <= 0 or (deadline is not None and _t.time() > deadline):
            break
        try:
            seg = seg1 if n == 1 else SegmentedForward(model, n, device, True, pool=pool, fused=seg1.fused,
                                                       warm=1, head_rows=head(n))
            ok, base = check_partial(model, device, seg, base=base)
            if ok:
                partial[n] = seg
            else:
                failed.append(n)
        except Exception as e:                      # e.g. out of memory: keep what we have
            failed.append(n)
            torch.cuda.empty_cache()
            if "out of memory" in repr(e).lower():
                break
        if (torch.cuda.memory_allocated() - m0) / 2 ** 20 > budget:
            break
    extra = (torch.cuda.memory_allocated() - m0) / 2 ** 20 if str(device).startswith("cuda") else 0
    return partial, dict(partial_lengths=len(partial), partial_failed=failed[:20],
                         partial_mib=round(extra), partial_budget_mib=round(budget),
                         partial_build_s=round(_t.time() - t0, 1))


class LazyToken:
    """The token of a non-final prompt chunk whose output head was skipped; materialize() computes it."""
    __slots__ = ("seg", "stash")

    def __init__(self, seg, stash):
        self.seg, self.stash = seg, stash


def _ctx(cache):
    return cache.get_seq_length() if hasattr(cache, "get_seq_length") else -1


class RealExecutor:
    def __init__(self, model, device: str, graphs=None, pipeline=None):
        """graphs: None = auto (piecewise CUDA graphs on a GPU, unless DOTC_GRAPHS=0), True = use the segmented
        forward even on CPU (eagerly, for tests), False = plain transformers forward.
        pipeline: None = auto (OFF unless DOTC_PIPELINE=1; measured on the T4 it did not help, see
        docs/research-what-is-left.md), True/False = force. With the pipeline on, a
        forward pass returns as soon as its kernels are queued; the engine reads each token back one forward
        later (issue_token / resolve), so the CPU prepares the next forward while the GPU computes this one.
        Same kernels, same order, one CUDA stream: the arithmetic is unchanged."""
        self.model = model
        self.device = device
        self.cuda = str(device).startswith("cuda")
        if graphs is None:
            graphs = self.cuda and os.environ.get("DOTC_GRAPHS", "1") != "0"
        self.seg1 = self.seg128 = None
        self.partial = {}
        self.graph_status = {"enabled": False}
        self.mf = None
        if graphs:
            gr = get_graphs(model, device, capture=self.cuda)
            self.seg1, self.seg128 = gr["seg1"], gr["seg128"]
            self.partial = gr.get("partial", {})
            self.mf = gr.get("multi")
            self.graph_status = dict(gr["status"], enabled=True)
        self.bdecs = gr.get("bdecode", {}) if graphs else {}
        # GPU clock keep-warm during idle gaps (dotc/keepwarm.py); graph executors only, so never the baseline
        self.warm = _keepwarm.make(self.graph_status) if (graphs and self.cuda) else None
        self.bdecode_ok = bool(self.bdecs) and self.seg1 is not None
        self.bdecode_max = max(self.bdecs) if self.bdecode_ok else 1
        self.multi_ok = self.mf is not None and self.seg128 is not None
        self.multi_max = _multi.max_chunks()
        self.multi_finals = os.environ.get("DOTC_MULTI_FINALS", "1") != "0"
        if pipeline is None:
            pipeline = self.cuda and os.environ.get("DOTC_PIPELINE", "0") == "1"
        self.pipeline = bool(pipeline)
        self._ring = None
        if self.pipeline and self.cuda:
            self._ring = torch.empty(256, dtype=torch.long).pin_memory()   # host slots for async token copies
        self._ring_i = 0
        self._inflight = []      # (kind, tokens, ctx, start_event, end_event, cpu_ms) awaiting GPU timing
        self.t0 = time.perf_counter()
        # online cost estimates (ms), exponential moving averages; seeded with rough T4 guesses
        self._dec_ema = _PRIOR["decode"]
        self._chunk_ema = _PRIOR["chunk"]     # full 128-token chunk that ends a prompt (computes logits)
        self._chunk_nf_ema = _PRIOR["chunk_nf"]   # full 128-token chunk inside a prompt (output head skipped)
        self.skip_head = os.environ.get("DOTC_SKIP_HEAD", "1") != "0"
        self._multi_base = _PRIOR["multi_base"]
        self._multi_per = _PRIOR["multi_per_chunk"]
        self._bdec_base = _PRIOR["bdecode_base"]
        self._bdec_per = _PRIOR["bdecode_per"]
        # measured time of one batched pass per number of streams (build-time timing on this GPU); the pass time
        # jumps where the kernel's row tile doubles (2-4 rows share one tile size, 5-8 the next), so a table, not
        # a line. Scaled online by the ratio of measured to table time.
        self._bdec_table = {int(k): float(v) for k, v in self.graph_status.get("bdecode_ms", {}).items()}
        self._bdec_scale = _PRIOR["bdecode_scale"]
        self.alpha = 0.2
        self.timing_log = []    # (kind, tokens, ctx, ms, end time ms) for calibration and the report

    # -- idle gaps (dotc/keepwarm.py)
    def on_step(self):
        """Work arrived (start of a step): stop the keep-warm kernel. Does not wait for the GPU."""
        if self.warm is not None:
            self.warm.stop()

    def on_idle(self):
        """No admitted or queued work left: the driver will wait for the next release. Keep the clock up."""
        if self.warm is not None:
            self.warm.start()

    # -- clock and estimates
    def now(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0

    def est_decode_ms(self, ctx: int) -> float:
        return self._dec_ema

    def est_chunk_ms(self, n: int, ctx: int, final: bool = True) -> float:
        # partial chunks cost less; keep a floor of one decode (fixed launch overhead)
        if n == 128 and not final and self.seg128 is not None and self.skip_head:
            return self._chunk_nf_ema
        return max(self._dec_ema, self._chunk_ema * n / 128.0)

    def est_multi_ms(self, P: int) -> float:
        """Estimated time of one multi pass of P full chunks (P = 1 runs on the single-chunk path)."""
        if P <= 0:
            return 0.0
        if P == 1:
            return self._chunk_nf_ema if (self.seg128 is not None and self.skip_head) else self._chunk_ema
        return self._multi_base + self._multi_per * P

    def est_bdecode_ms(self, ctxs) -> float:
        """Estimated time of one batched decode pass over these streams (one stream: a single decode)."""
        if not ctxs:
            return 0.0
        if len(ctxs) == 1:
            return self.est_decode_ms(ctxs[0])
        return min(self._pass_ms(len(ctxs)), len(ctxs) * self._dec_ema)

    def _pass_ms(self, B: int) -> float:
        """Estimated time of a batched pass of B streams (without the one-by-one alternative)."""
        if self._bdec_table:
            bigger = [b for b in self._bdec_table if b >= B]
            base = self._bdec_table[min(bigger)] if bigger else self._bdec_table[max(self._bdec_table)] * B / max(self._bdec_table)
            return base * self._bdec_scale
        return self._bdec_base + self._bdec_per * B

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def _start(self):
        if self.pipeline and self.cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        return None

    def _finish(self, kind, n, ctx, t_cpu, ev0):
        """Record the cost of a forward. Synchronous mode: wall time after a sync. Pipelined mode: the forward's
        effective cost is max(GPU time, CPU time to queue it); GPU time is read once its end event is done."""
        if ev0 is None:
            self._sync()
            self._account(kind, n, ctx, self.now() - t_cpu)
            return
        ev1 = torch.cuda.Event(enable_timing=True)
        ev1.record()
        self._inflight.append((kind, n, ctx, ev0, ev1, self.now() - t_cpu))
        self._poll_timing()

    def _poll_timing(self, wait=False):
        while self._inflight:
            kind, n, ctx, ev0, ev1, cpu_ms = self._inflight[0]
            if not wait and not ev1.query():
                return
            ev1.synchronize()
            self._inflight.pop(0)
            self._account(kind, n, ctx, max(ev0.elapsed_time(ev1), cpu_ms))

    def _account(self, kind, n, ctx, ms):
        if kind == "decode":
            self._dec_ema += self.alpha * (ms - self._dec_ema)
            _PRIOR["decode"] = self._dec_ema
        elif kind == "chunk_nf":
            self._chunk_nf_ema += self.alpha * (ms - self._chunk_nf_ema)
            _PRIOR["chunk_nf"] = self._chunk_nf_ema
        elif kind == "multi":
            self._multi_per += self.alpha * ((ms - self._multi_base) / n - self._multi_per)
            _PRIOR["multi_per_chunk"] = self._multi_per
        elif kind == "bdecode":
            if self._bdec_table:
                # one pass's ratio to the build-time table, clamped (round 20): a single slow pass (e.g. a stream's
                # first decode building its shadow, 33 vs 21 ms on strict P4) must not move the estimate much,
                # since the estimate carries over to later engines in the same worker
                ratio = min(1.25, max(0.8, ms / max(1e-3, self._pass_ms(n) / self._bdec_scale)))
                self._bdec_scale += self.alpha * (ratio - self._bdec_scale)
                _PRIOR["bdecode_scale"] = self._bdec_scale
            else:
                self._bdec_per += self.alpha * ((ms - self._bdec_base) / n - self._bdec_per)
                _PRIOR["bdecode_per"] = self._bdec_per
        elif n == 128:
            self._chunk_ema += self.alpha * (ms - self._chunk_ema)
            _PRIOR["chunk"] = self._chunk_ema
        self.timing_log.append((kind, n, ctx, round(ms, 3), round(self.now(), 3)))

    def issue_token(self, tok):
        """Start copying a [1,1] device token to the host without waiting; resolve() returns it as an int."""
        if self._ring is None:
            return tok
        slot = self._ring[self._ring_i:self._ring_i + 1]
        self._ring_i = (self._ring_i + 1) % len(self._ring)
        slot.copy_(tok.view(1), non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        return (slot, ev)

    def resolve(self, handle) -> int:
        if self._ring is None:
            return int(handle.item())
        slot, ev = handle
        ev.synchronize()                 # waits for this token only, not for forwards queued after it
        self._poll_timing()
        return int(slot[0])

    # -- model calls
    @torch.inference_mode()
    def prefill(self, cache, ids, final: bool = True, cap_hint: int = 0):
        """One prompt chunk. final=False means more chunks of this prompt follow, so nobody needs this chunk's
        token right now: on the graph path the output head is skipped and a LazyToken is returned instead.
        cap_hint: the request's final length (prompt + outputs), so its attention shadow is sized once."""
        t = self.now()
        ev0 = self._start()
        seg = self.seg128 if len(ids) == 128 else self.partial.get(len(ids))
        kind = "chunk"
        if seg is not None:
            if cache is None:
                cache = DynamicCache(config=self.model.config)     # what the model creates itself
            if cap_hint and not hasattr(cache, _shadow.HINT):
                setattr(cache, _shadow.HINT, cap_hint)
            if not final and seg is self.seg128 and self.skip_head:
                _, stash = seg.run(cache, ids, cache.get_seq_length(), logits=False)
                tok = LazyToken(seg, stash)
                kind = "chunk_nf"
            else:
                tok, _ = seg.run(cache, ids, cache.get_seq_length())
                tok = tok.clone()                                  # the graph's buffer is reused next call
            out_cache = cache
        else:
            x = torch.tensor([ids], dtype=torch.long)
            if self.cuda:
                x = (x.pin_memory() if self.pipeline else x).to(self.device, non_blocking=self.pipeline)
            out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
            tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)          # shape [1, 1]
            out_cache = out.past_key_values
        self._finish(kind, len(ids), _ctx(out_cache), t, ev0)
        return out_cache, tok

    def new_cache(self):
        return DynamicCache(config=self.model.config)

    @torch.inference_mode()
    def prefill_multi(self, items):
        """items: [(cache, ids, final)], full 128-token chunks in the order the single path would run them. One
        chunk: the single path. Several: one multi pass (dotc/multi.py), then each final chunk is finished with
        the single path's own last graph segment (its token), and the others keep a lazy token."""
        if len(items) == 1:
            cache, ids, final = items[0]
            return [self.prefill(cache, ids, final=final)[1]]
        t = self.now()
        ev0 = self._start()
        seen = {}
        pieces = []
        for cache, ids, _ in items:
            k = id(cache)
            start = seen.get(k, cache.get_seq_length())
            pieces.append((cache, ids, start))
            seen[k] = start + len(ids)
        stashes = self.mf.run(pieces)
        toks = []
        for (cache, ids, final), st in zip(items, stashes):
            if final:
                tok, _ = self.seg128.finish(st)
                toks.append(tok.clone())
            else:
                toks.append(LazyToken(self.seg128, st))
        self._finish("multi", len(items), -1, t, ev0)
        return toks

    @torch.inference_mode()
    def materialize(self, tok):
        """Device token for a chunk whose output head was skipped (see SegmentedForward.finish)."""
        if isinstance(tok, LazyToken):
            t, _ = tok.seg.finish(tok.stash)
            self.counters_materialized = getattr(self, "counters_materialized", 0) + 1
            return t.clone()
        return tok

    @torch.inference_mode()
    def decode(self, cache, tok):
        t = self.now()
        ev0 = self._start()
        if self.seg1 is not None:
            nxt, _ = self.seg1.run(cache, tok, cache.get_seq_length())
            nxt = nxt.clone()
            out_cache = cache
        else:
            out = self.model(input_ids=tok, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            out_cache = out.past_key_values
        self._finish("decode", 1, _ctx(out_cache), t, ev0)
        return out_cache, nxt

    @torch.inference_mode()
    def decode_multi(self, items):
        """items: [(cache, last token)] of distinct requests. One item: the single path. Several: one batched pass
        (dotc/bdecode.py) in which every row keeps the bits of its own single-stream decode."""
        if len(items) == 1 or self._pass_ms(len(items)) >= len(items) * self._dec_ema:
            return [self.decode(c, x)[1] for c, x in items]      # one by one is faster for so few streams
        t = self.now()
        ev0 = self._start()
        tok = self.bdecs[len(items)].run([c for c, _ in items], [x for _, x in items])
        toks = [tok[b:b + 1].clone() for b in range(len(items))]     # the pass's buffer is reused next call
        self._finish("bdecode", len(items), -1, t, ev0)
        return toks

    def release(self, cache):
        """A request finished: free its decode-attention shadow (the KV cache itself stays for prefix reuse)."""
        if cache is not None:
            _shadow.release(cache)

    def to_host(self, h) -> int:
        return int(h.item())

    def flush(self):
        self._poll_timing(wait=True)

    def token_handle(self, t: int):
        return torch.tensor([[t]], dtype=torch.long, device=self.device)

    @torch.inference_mode()
    def clone(self, cache, length):
        """Fresh DynamicCache holding the first `length` positions of `cache` (all if None)."""
        data = []
        for layer in cache.layers:
            k, v = layer.keys, layer.values
            if length is not None:
                k, v = k[..., :length, :], v[..., :length, :]
            data.append((k, v))
        return DynamicCache(ddp_cache_data=data)   # each layer does cat([empty, k]) -> contiguous copy
