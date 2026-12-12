import os, sys
sys.path[:0] = [os.getcwd(), "my_submission", "my_submission/exp"]
from functools import partial
from kbench import *
import solution as sol, rec2, convd

def conv_decode():
    c = {"current": sol.conv1d_decode, "packed64": convd.conv1d_decode}
    for n, f in c.items(): check("conv1d_decode", n, f)
    for _ in range(2): race("conv1d_decode", c)
    for j in (sol.conv1d_decode_kernel, convd.packed_kernel):
        print("best configs:", {str(k)[:60]: str(v) for k, v in j.best_configs.items()} if hasattr(j, "best_configs") else getattr(j, "configs_per_key", getattr(j, "cache", "?")), flush=True)

def prefill():
    R = rec2.rec2_prefill
    c = {"v4": sol.gdn_prefill}
    for ro, co, r2, ci in [(8,4,2,8),(8,4,2,4),(8,4,2,2),(16,2,1,8),(16,2,1,4),(4,8,4,4),(4,8,4,2)]:
        c[f"rec2 {ro}x{co} thr, {r2*8}x{ci} patch"] = partial(R, RO=ro, CO=co, R2=r2, CI=ci)
    c["rec2 16x2 thr, 8x4 patch, no prefetch"] = partial(R, RO=16, CO=2, R2=1, CI=4, PF=False)
    for n in list(c):
        if n == "v4": continue
        try: check("gdn_prefill", n, c[n], [(1, 1), (2, 37), (3, 1000)])
        except Exception as ex: print(n, "crashed", type(ex).__name__, str(ex)[:500], flush=True); c.pop(n)
    race("gdn_prefill", c)
section(conv_decode); section(prefill)
