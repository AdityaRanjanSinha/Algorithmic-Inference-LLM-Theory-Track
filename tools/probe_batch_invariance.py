"""Research probe (run on the Colab T4): would batching be exact?

Our engine never batches, because the oracle runs one request per forward and a GPU matrix multiply can
round differently when it multiplies 8 rows at once instead of 1 (different kernel, different summation
order). This script measures that risk directly, so the report can say WHY we stayed with one request per
forward instead of only asserting it.

    python tools/probe_batch_invariance.py --inputs public-inputs.json --out results/batch_probe.json

Part 1: for every linear-layer shape in Qwen2.5-1.5B, is row 0 of an 8-row (or 128-row) product bitwise
        equal to the same row computed alone?
Part 2: end to end, greedy decode the public prompts as one padded batch and compare with each prompt run
        alone (our oracle). Reports how many requests differ and the first differing position.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotc.oracle import oracle_tokens  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", default="public-inputs.json")
ap.add_argument("--out", default="results/batch_probe.json")
ap.add_argument("--new-tokens", type=int, default=24)
args = ap.parse_args()
assert torch.cuda.is_available()
dev = "cuda"
res = {"gpu": torch.cuda.get_device_name(0), "gemm": [], "end_to_end": {}}

torch.manual_seed(0)
shapes = {"q_proj/o_proj": (1536, 1536), "k_proj/v_proj": (1536, 256), "gate/up": (1536, 8960),
          "down": (8960, 1536), "lm_head": (1536, 151936)}
for name, (k, n) in shapes.items():
    W = (torch.randn(n, k, device=dev) * 0.02).half()
    for M in (8, 128):
        x = torch.randn(M, k, device=dev).half()
        alone = F.linear(x[:1], W)
        rows = F.linear(x, W)[:1]
        eq = torch.equal(alone, rows)
        res["gemm"].append(dict(layer=name, rows=M, bitwise_equal=bool(eq),
                                max_abs_diff=float((alone.float() - rows.float()).abs().max())))
        print(f"{name:14s} M={M:3d}: row 0 bitwise equal to M=1? {eq}")

from transformers import Qwen2ForCausalLM  # noqa: E402
model = Qwen2ForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", revision="8faed761d45a263340a0528343f099c05c9a4323",
                                         dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()
data = json.loads(Path(args.inputs).read_text())
prompts = [r["prompt_ids"] for r in data["burst"]][:8]
want = [oracle_tokens(model, dev, p, args.new_tokens) for p in prompts]
L = max(len(p) for p in prompts)
ids = torch.zeros(len(prompts), L, dtype=torch.long, device=dev)
att = torch.zeros_like(ids)
for i, p in enumerate(prompts):
    ids[i, L - len(p):] = torch.tensor(p, device=dev)
    att[i, L - len(p):] = 1
with torch.inference_mode():
    out = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=args.new_tokens,
                         min_new_tokens=args.new_tokens, do_sample=False, pad_token_id=0, eos_token_id=None)
got = out[:, L:].tolist()
diffs = []
for i, (g, w) in enumerate(zip(got, want)):
    pos = next((j for j, (a, b) in enumerate(zip(g, w)) if a != b), None)
    if pos is not None:
        diffs.append(dict(request=i, first_diff_position=pos))
res["end_to_end"] = dict(requests=len(prompts), differing=len(diffs), details=diffs,
                         note="batched = whole prompt in one padded forward, then batched decode")
print(f"batched greedy decode differs from one-at-a-time on {len(diffs)} of {len(prompts)} requests: {diffs}")
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(res, indent=1))
print("wrote", args.out)
