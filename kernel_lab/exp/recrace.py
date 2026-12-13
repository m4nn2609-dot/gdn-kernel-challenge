"""Token-by-token prefill layouts against v4 and the chunked kernels on the laptop GPU (Ampere: it HAS tensor cores)."""
import sys, os
sys.path[:0] = [os.getcwd(), "kernel_lab", "kernel_lab/exp"]
from functools import partial
import torch, solution as new, base_v4 as old, rec2
from localcheck import P
from gdnbench.kernel_bench import make_inputs
from gdnbench.timing import L2Flush, Spin, interleaved
torch.set_grad_enabled(False)
c = {"v4": old.gdn_prefill, "chunked": new.gdn_prefill}
for ro, co, r2, ci, nw in [(16,2,1,2,1), (16,2,1,4,1), (16,2,1,8,1), (8,4,2,4,1), (16,4,1,2,2), (16,4,1,4,2), (16,1,1,4,1)]:
    if ro * co >= 32 * nw: c[f"{ro}x{co} r{r2*8} c{ci} w{nw}"] = partial(rec2.rec2_prefill, RO=ro, CO=co, R2=r2, CI=ci, nw=nw)
for s in [(1, 4096), (4, 2048), (8, 512)]:
    a = make_inputs("gdn_prefill", s, P, 0)
    t = interleaved({n: (lambda r, f=f: f(*a)) for n, f in c.items()}, flush=L2Flush(), spin=Spin(1.0))
    print(str(s), "  ".join(f"[{n}] {v['median_ms']:.2f} ({t['v4']['median_ms']/v['median_ms']:.2f}x)" for n, v in t.items()), flush=True)
