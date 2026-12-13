import os, sys, subprocess, itertools
sys.path[:0] = [os.getcwd(), "my_submission", "my_submission/exp"]
from functools import partial
from kbench import *
import triton, solution as new, base_v4 as old, rec, rec2, rec3, convd, variants, ranges
print("torch", torch.__version__, "triton", triton.__version__, torch.cuda.get_device_name(0), flush=True)
C = triton.Config

def correctness():
    for slot in ("conv1d_prefill", "conv1d_decode", "gdn_prefill", "gdn_decode", "gated_rmsnorm"): check(slot, "new", getattr(new, slot))
def range_test(): ranges.run("v4", old.gdn_prefill); ranges.run("new", new.gdn_prefill)
def prefill():
    v = dict(s32=variants.make("s32", variants.SCAN32), is32=variants.make("is32", variants.SCAN32 + variants.INV32), fp16=variants.make("fp16", variants.FP16))
    c = {"v4": old.gdn_prefill, "new (bf16 scratch)": new.gdn_prefill, "fp16 scratch": v["fp16"].gdn_prefill,
         "fp32 dots in scan": v["s32"].gdn_prefill, "fp32 dots in scan+inv": v["is32"].gdn_prefill}
    for n in ("fp32 dots in scan", "fp32 dots in scan+inv"): check("gdn_prefill", n, c[n], [(1, 1), (2, 37), (3, 1000)])
    for _ in range(2): race("gdn_prefill", c)
    print("--- fp16 inputs (what the Backbone passes)", flush=True)
    race("gdn_prefill", c, [(1, 4096), (8, 512)], cast=torch.float16)
def recurrent():
    c = {"v4": old.gdn_prefill, "rec 16x8 eager": partial(rec.rec_prefill, RI=16, CI=8, RO=8, CO=4, lazy=False)}
    for ro, co, r2, ci in [(8,4,2,8),(8,4,2,4),(16,2,1,8),(16,2,1,4)]:
        c[f"rec2 {ro}x{co} {r2*8}x{ci}"] = partial(rec2.rec2_prefill, RO=ro, CO=co, R2=r2, CI=ci)
        c[f"rec3 {ro}x{co} {r2*8}x{ci}"] = partial(rec3.rec3_prefill, RO=ro, CO=co, R2=r2, CI=ci)
    for n in list(c):
        if n != "v4" and not check("gdn_prefill", n, c[n], [(1, 1), (2, 37), (3, 1000)]): c.pop(n)
    race("gdn_prefill", c, [(1, 4096), (4, 2048), (1, 16384), (8, 512), (32, 256)])
def others():
    check("conv1d_decode", "packed64", convd.conv1d_decode)
    race("conv1d_decode", {"v4": old.conv1d_decode, "new": new.conv1d_decode, "packed64": convd.conv1d_decode})
    for slot in ("conv1d_prefill", "gdn_decode", "gated_rmsnorm"): race(slot, {"v4": getattr(old, slot), "new": getattr(new, slot)})
def surveys():
    pre = [(1, 64), (1, 512), (8, 512), (1, 4096), (4, 2048), (1, 16384)]
    survey("conv1d_prefill", new, "conv1d_prefill_kernel", pre, 6, configs=[C({"BLOCK_T": t, "BLOCK_C": c}, num_warps=w) for t in (16, 32, 64) for c in (64, 128, 256) for w in (4, 8)])
    survey("gdn_prefill", new, "gdn_prefill_inv_kernel", pre, 5)
    survey("gdn_prefill", new, "gdn_prefill_prep_kernel", pre, 5, configs=[C({"BD": b}, num_warps=w, num_stages=1) for b in (32, 64, 128) for w in (2, 4, 8)])
    survey("gdn_prefill", new, "gdn_prefill_scan_kernel", pre + [(32, 128)], 6, configs=[C({"BV": b}, num_warps=w, num_stages=1) for b in (16, 32, 64) for w in (2, 4, 8)])
    B = [1, 8, 32, 64, 256]
    survey("conv1d_decode", new, "conv1d_decode_kernel", B, 5, configs=[C({"BLOCK": b}, num_warps=w) for b in (64, 128, 256, 512, 1024) for w in (1, 2, 4, 8)])
    survey("gdn_decode", new, "gdn_decode_kernel", B, 5, configs=[C({"BV": b}, num_warps=w) for b in (8, 16, 32, 64) for w in (1, 2, 4, 8)])
    survey("gated_rmsnorm", new, "my_kernel", [16, 512, 4096, 65536, 262144], 5, configs=[C({"ROWS": r}, num_warps=w) for r in (1, 2, 4, 8, 16, 32) for w in (1, 2, 4, 8)])
def first_call(): subprocess.run([sys.executable, "-u", "my_submission/exp/firstcall.py", "base_v4", "solution"], env={**os.environ, "PYTHONWARNINGS": "ignore"})
for f in (correctness, range_test, prefill, others, first_call, surveys, recurrent): section(f)   # most important first
