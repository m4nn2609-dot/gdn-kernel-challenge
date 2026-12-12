import sys, os
sys.path[:0] = [os.getcwd(), "kernel_lab", "kernel_lab/exp"]
from functools import partial
import torch
from try_rec import inputs, err, ms
from gdnbench import reference as REF
import rec2, rec3, convd, solution as sol
print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info(), flush=True)
V = {}
for ro, co, r2, ci in [(8,4,2,8),(8,4,2,4),(16,2,1,8),(16,2,1,4)]:
    V[f"rec2 {ro}x{co} {r2*8}x{ci}"] = partial(rec2.rec2_prefill, RO=ro, CO=co, R2=r2, CI=ci)
    V[f"rec3 {ro}x{co} {r2*8}x{ci}"] = partial(rec3.rec3_prefill, RO=ro, CO=co, R2=r2, CI=ci)
cases = [(1,1),(2,37),(3,1000)]
for n, f in {}.items():
    e = []
    for c in cases:
        torch.manual_seed(1); x = inputs(*c); ro_, rs = REF.gdn_prefill(*x); o, s = f(*x); e.append((err(o, ro_), err(s, rs)))
    print(n, e, flush=True)
for shape in [(4,1024),(1,8192)]:
    x = inputs(*shape)
    for n, f in {"v4": sol.gdn_prefill, **V}.items(): print(shape, n, round(ms(lambda: f(*x), 9), 2), "ms", flush=True)
