"""Both gdn_prefill algorithms: correctness on every shape (bf16 + fp16), out-of-range inputs, extra shapes, speed."""
import sys, os, types, time
sys.path[:0] = [os.getcwd(), "kernel_lab", "kernel_lab/exp"]
from functools import partial
import torch, solution as m, base_v4 as old, rec2, ranges
from localcheck import P, run
from gdnbench.kernel_bench import make_inputs
from gdnbench.settings import CHECK_SHAPES, BENCH_SHAPES
from gdnbench.timing import L2Flush, Spin, interleaved
torch.set_grad_enabled(False)
small = torch.cuda.mem_get_info()[1] < 6e9
shapes = CHECK_SHAPES["gdn_prefill"] + [s for s in BENCH_SHAPES["gdn_prefill"] if not (small and s == (1, 16384))]
shapes += [(64, 9), (5, 333), (1, 2), (1, 4095)]
alg = {"steps": m._prefill_steps, "chunked": m._prefill_chunked}
for n, f in alg.items():
    t0 = time.time(); run(types.SimpleNamespace(gdn_prefill=f), "gdn_prefill", shapes, n); print(f"   ({time.time() - t0:.0f}s)")
ranges.run("steps", m._prefill_steps)
c = {"v4": old.gdn_prefill, **alg, "picked": m.gdn_prefill, "rec2 (T4 winner)": partial(rec2.rec2_prefill, RO=16, CO=2, R2=1, CI=4)}
for s in [(1, 4096), (4, 2048), (8, 512)]:
    a = make_inputs("gdn_prefill", s, P, 0)
    t = interleaved({n: (lambda r, f=f: f(*a)) for n, f in c.items()}, flush=L2Flush(), spin=Spin(1.0))
    print(str(s), "  ".join(f"[{n}] {v['median_ms']:.2f}ms {t['v4']['median_ms']/v['median_ms']:.2f}x" for n, v in t.items()), flush=True)
