import os, sys, time
sys.path[:0] = [os.getcwd(), "my_submission", "my_submission/exp"]
from functools import partial
from kbench import *
import solution as sol, rec2, rec3, convd, base_v4

def prefill():
    c = {"v4": base_v4.gdn_prefill}
    for ro, co, r2, ci in [(8,4,2,8),(8,4,2,4),(8,4,2,2),(16,2,1,8),(16,2,1,4)]:
        c[f"rec2 {ro}x{co} thr {r2*8}x{ci}"] = partial(rec2.rec2_prefill, RO=ro, CO=co, R2=r2, CI=ci)
        c[f"rec3 {ro}x{co} thr {r2*8}x{ci}"] = partial(rec3.rec3_prefill, RO=ro, CO=co, R2=r2, CI=ci)
    for n in list(c):
        if n != "v4" and not check("gdn_prefill", n, c[n], [(1, 1), (2, 37), (3, 1000)]): c.pop(n)
    race("gdn_prefill", c)
def conv_survey():
    for n, f in {"packed64": convd.conv1d_decode}.items(): check("conv1d_decode", n, f)
    race("conv1d_decode", {"current": sol.conv1d_decode, "packed64": convd.conv1d_decode})
    survey("conv1d_decode", convd, "packed_kernel")
def decode_survey(): survey("gdn_decode", sol, "gdn_decode_kernel")
def rms_survey(): survey("gated_rmsnorm", sol, "my_kernel")
def convp_survey(): survey("conv1d_prefill", sol, "conv1d_prefill_kernel")
for f in (prefill, conv_survey, decode_survey, rms_survey, convp_survey): section(f)
