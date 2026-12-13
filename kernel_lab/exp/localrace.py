"""v4 vs lab version vs fp32-dot variant on the laptop GPU, interleaved, cold L2."""
import sys, os
sys.path[:0] = [os.getcwd(), "kernel_lab", "kernel_lab/exp"]
import torch, solution as new, base_v4 as old, variants
from localcheck import P
from gdnbench.kernel_bench import make_inputs, SPEC
from gdnbench.timing import L2Flush, Spin, interleaved
s32 = variants.make("s32", variants.SCAN32)
for slot, shapes in dict(gdn_prefill=[(1, 4096), (4, 2048)], conv1d_prefill=[(1, 4096), (4, 2048)], conv1d_decode=[1, 32, 256], gdn_decode=[1, 32, 256], gated_rmsnorm=[16, 4096, 65536, 262144]).items():
    for s in shapes:
        a = make_inputs(slot, s, P, 0); ip = SPEC[slot]["inplace"]; keep = [a[i].clone() for i in ip]
        def prep(n, r):
            for i, k in zip(ip, keep): a[i].copy_(k)
        c = {"v4": getattr(old, slot), "new": getattr(new, slot)}
        if slot == "gdn_prefill": c["new, fp32 dots"] = s32.gdn_prefill
        t = interleaved({n: (lambda r, f=f: f(*a)) for n, f in c.items()}, prepare=prep if ip else None, flush=L2Flush(), spin=Spin(1.0))
        print(f"{slot:<15}{str(s):>12}  " + "   ".join(f"{n} {v['median_ms']:.4f} ({t['v4']['median_ms']/v['median_ms']:.2f}x)" for n, v in t.items()), flush=True)
        del a, keep; torch.cuda.empty_cache()
