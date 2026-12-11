"""Dev script (not part of the submission): full evaluate.py run, then p50/p95/p99 latency for the e2e scenarios.

Run:  .venv\\Scripts\\python.exe kaggle_runner\\run_on_kaggle.py --script kaggle_runner\\full_p95.py
evaluate.py only reports medians; this adds tail latency (p95/p99) of the baseline vs my_submission backbones.
"""
import os
import subprocess
import sys

sys.path.insert(0, os.getcwd())

print("dev script: full evaluate.py (all kernels + e2e, no --quick)", flush=True)
r = subprocess.run([sys.executable, "-u", "evaluate.py", "my_submission"])
print("evaluate.py exit code:", r.returncode, flush=True)

import torch  # noqa: E402

from gdnbench import baseline_slots, load_dims, load_submission, model_path  # noqa: E402
from gdnbench.backbone import SlotBackbone  # noqa: E402
from gdnbench.settings import E2E_SCENARIOS  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

PREFILL_RUNS = 30
DECODE_ROUNDS = 4            # x steps per scenario (32) -> 128 single-step samples


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def timed(fn):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    s.record()
    fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e)


@torch.no_grad()
def samples(bb, sc):
    B, T = sc["batch"], sc["prompt"]
    out = []
    if sc["kind"] == "prefill":
        for i in range(PREFILL_RUNS + 2):
            g = torch.Generator(device="cuda").manual_seed(i)
            p = torch.randint(1000, 150000, (B, T), generator=g, device="cuda")
            t = timed(lambda: bb.prefill(p, T))
            if i >= 2:                                   # first 2 = warm-up (autotune, compile)
                out.append(t)
        return out
    steps = sc["steps"]
    for i in range(DECODE_ROUNDS + 1):
        g = torch.Generator(device="cuda").manual_seed(i)
        p = torch.randint(1000, 150000, (B, T), generator=g, device="cuda")
        nxt = torch.randint(1000, 150000, (B, steps), generator=g, device="cuda")
        bb.prefill(p, T + steps)
        for s in range(steps):
            t = timed(lambda: bb.decode(nxt[:, s]))
            if i >= 1:                                   # round 0 = warm-up
                out.append(t)
    return out


path = model_path()
dims = load_dims(path)
weights = load_weights(path)
sub = load_submission("my_submission")
cands = {"baseline": SlotBackbone(weights, dims, baseline_slots())}
cands["submission"] = sub.backbone(dict(weights), dims) if sub.backbone else SlotBackbone(weights, dims, sub.slots)

print("\n=============================== LATENCY (ms) ===============================", flush=True)
print(f"{'scenario':<20}{'who':<12}{'n':>5}{'p50':>10}{'p95':>10}{'p99':>10}{'max':>10}", flush=True)
for sc in E2E_SCENARIOS:
    res = {}
    for name, bb in cands.items():
        xs = samples(bb, sc)
        res[name] = xs
        if isinstance(bb, SlotBackbone):                 # drop the KV/state cache, like gdnbench's _free()
            bb.cache = None
        print(f"{sc['name']:<20}{name:<12}{len(xs):>5}{pct(xs, 50):>10.2f}{pct(xs, 95):>10.2f}{pct(xs, 99):>10.2f}"
              f"{max(xs):>10.2f}", flush=True)
        torch.cuda.empty_cache()
    print(f"{sc['name']:<20}{'speedup':<12}{'':>5}{pct(res['baseline'], 50) / pct(res['submission'], 50):>9.2f}x"
          f"{pct(res['baseline'], 95) / pct(res['submission'], 95):>9.2f}x", flush=True)
print("(decode rows are ms per single decode step; prefill rows are ms per whole prefill)", flush=True)
