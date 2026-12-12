import os, sys
sys.path[:0] = [os.getcwd(), "my_submission", "my_submission/exp"]
from functools import partial
from kbench import *
import solution as sol, rec

def prefill_rec():
    R = rec.rec_prefill
    c = {"v4": sol.gdn_prefill,
         "rec 16x8 8x4": partial(R, RI=16, CI=8, RO=8, CO=4), "rec 16x8 8x4 eager": partial(R, RI=16, CI=8, RO=8, CO=4, lazy=False),
         "rec 16x4 8x4": partial(R, RI=16, CI=4, RO=8, CO=4), "rec 8x8 16x2": partial(R, RI=8, CI=8, RO=16, CO=2),
         "rec 8x4 16x2": partial(R, RI=8, CI=4, RO=16, CO=2), "rec 8x8 16x4 w2": partial(R, RI=8, CI=8, RO=16, CO=4, nw=2)}
    for n in list(c):
        try: check("gdn_prefill", n, c[n], [(1, 1), (2, 37), (1, 64), (3, 1000)])
        except Exception as ex: print(n, "crashed", type(ex).__name__, str(ex)[:500], flush=True); c.pop(n)
    race("gdn_prefill", c)
    regs(rec.rec_kernel, "rec"); regs(rec.stats_kernel, "stats")
    qkv, a, b, A, db = make_inputs("gdn_prefill", (1, 4096), P, 0)
    s = torch.empty(16 * 4096, 8, device="cuda")
    for nt in (1, 4, 16):
        f = lambda r: rec.stats_kernel[(1, 4096 // nt, 16)](qkv, a, b, A, db, s, 1, 4096, 0.1, H=16, D=128, NT=nt, num_warps=1)
        print("stats NT", nt, interleaved({"s": f}, flush=L2Flush(), spin=Spin(1.0), target_s=.3), flush=True)
section(prefill_rec)
