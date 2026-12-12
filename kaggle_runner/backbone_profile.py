"""Dev script (not part of the submission): full e2e evaluation, then which GPU kernels the Backbone spends time in."""
import os
import subprocess
import sys

sys.path.insert(0, os.getcwd())
r = subprocess.run([sys.executable, "-u", "evaluate.py", "my_submission", "--e2e-only"])
print("evaluate.py exit code:", r.returncode, flush=True)

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from gdnbench import load_dims, load_submission, model_path  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

torch.set_grad_enabled(False)
path = model_path()
d = load_dims(path)
mine = load_submission("my_submission").backbone(load_weights(path), d)


def top(label, fn, n=16):
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    agg = {}
    for e in p.events():
        if str(e.device_type).upper().endswith("CUDA"):
            t, c = agg.get(e.name, (0.0, 0))
            agg[e.name] = (t + e.time_range.elapsed_us() / 1e3, c + 1)
    print(f"\n{label}: GPU busy {sum(t for t, _ in agg.values()):.2f} ms, {sum(c for _, c in agg.values())} events", flush=True)
    for name, (t, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:n]:
        print(f"  {t:9.3f} ms  x{c:<4} {name[:130]}", flush=True)


for B, T in ((1, 4096), (8, 512)):
    ids = torch.randint(1000, 150000, (B, T), device="cuda")
    for _ in range(2):
        mine.prefill(ids, T)
    top(f"prefill {B}x{T}", lambda: mine.prefill(ids, T))
for B, T in ((1, 512), (32, 256)):
    ids = torch.randint(1000, 150000, (B, T), device="cuda")
    mine.prefill(ids, T + 32)
    for _ in range(3):
        mine.decode(ids[:, 0])
    top(f"decode b{B}", lambda: mine.decode(ids[:, 0]))

# the CUDA graph on its own: the same decode step run eagerly vs replayed, wall-clock time per step
import time  # noqa: E402

print("\nGRAPH vs EAGER (wall ms per decode step)", flush=True)
for B, T in ((1, 512), (32, 256)):
    ids = torch.randint(1000, 150000, (B, T), device="cuda")
    res = {}
    for name, step in (("eager", lambda: (mine.st.ids.copy_(ids[:, 0]), mine._step(mine.st))),
                       ("graph", lambda: mine.decode(ids[:, 0]))):
        mine.prefill(ids, T + 64)
        for _ in range(4):
            step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(32):
            step()
        torch.cuda.synchronize()
        res[name] = (time.perf_counter() - t0) / 32 * 1e3
    print(f"  b{B}: eager {res['eager']:.2f}  graph {res['graph']:.2f}  -> {res['eager'] / res['graph']:.2f}x", flush=True)
