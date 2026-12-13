"""T4 test of the final kernels: correctness, odd shapes, odd ranges, speed vs the baseline and vs v4, first call, settings."""
import os, subprocess, sys
sys.path[:0] = [os.getcwd(), "my_submission", "my_submission/exp"]
from kbench import *
import triton, solution as new, base_v4 as old, ranges
print("torch", torch.__version__, "triton", triton.__version__, torch.cuda.get_device_name(0), flush=True)
C = triton.Config
SLOTS = ("gdn_prefill", "conv1d_decode", "gated_rmsnorm", "conv1d_prefill", "gdn_decode")

def correctness():
    print("sm", torch.cuda.get_device_capability(), flush=True)
    for s in SLOTS: check(s, "new", getattr(new, s))
    odd = [(64, 9), (5, 333), (1, 2), (1, 4095), (64, 300)]
    check("gdn_prefill", "new, extra shapes", new.gdn_prefill, odd)
    ranges.run("new", new.gdn_prefill)
def speed():
    base = baseline_slots()
    base = base if isinstance(base, dict) else {s: getattr(base, s) for s in SLOTS}
    for s in SLOTS: race(s, {"baseline": base[s], "v4": getattr(old, s), "new": getattr(new, s)})
def prefill_algorithms():
    race("gdn_prefill", {"v4": old.gdn_prefill, "token by token": new._prefill_steps, "chunked": new._prefill_chunked})
def first_call(): subprocess.run([sys.executable, "-u", "my_submission/exp/firstcall.py", "solution"], env={**os.environ, "PYTHONWARNINGS": "ignore"})
def settings():
    survey("gdn_prefill", new, "gdn_prefill_steps_kernel", [(1, 64), (1, 512), (8, 512), (1, 4096), (4, 2048), (1, 16384), (32, 128)], 8)
    survey("conv1d_decode", new, "conv1d_decode_kernel")
    survey("gated_rmsnorm", new, "my_kernel")
for f in (correctness, speed, prefill_algorithms, first_call, settings): section(f)
