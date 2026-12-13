"""Correctness of all five kernels with synthetic layer parameters (no model download). Usage: localcheck.py [module] [--configs]"""
import sys, os, types, importlib
sys.path[:0] = [os.getcwd(), "kernel_lab", "kernel_lab/exp"]
import torch
from gdnbench.kernel_bench import make_inputs, check_case, SPEC
from gdnbench.settings import CHECK_SHAPES, BENCH_SHAPES
torch.set_grad_enabled(False)
g = torch.Generator(device="cuda").manual_seed(0)
H, D, K = 16, 128, 4; C = 3 * H * D
lay = dict(conv_w=(torch.randn(C, K, generator=g, device="cuda") * .3).bfloat16(),
           A_log=(torch.rand(H, generator=g, device="cuda") * 15 + 1).log(), dt_bias=torch.randn(H, generator=g, device="cuda") * 2 - 3,
           norm_w=1 + .2 * torch.randn(D, generator=g, device="cuda"))
P = types.SimpleNamespace(H=H, D=D, C=C, K=K, eps=1e-6, pick=lambda i: lay)
TUNED = dict(conv1d_prefill=["conv1d_prefill_kernel"], conv1d_decode=["conv1d_decode_kernel"], gdn_decode=["gdn_decode_kernel"],
             gated_rmsnorm=["my_kernel"], gdn_prefill=["gdn_prefill_inv_kernel", "gdn_prefill_prep_kernel", "gdn_prefill_scan_kernel"])
def half(args): return tuple(a.half() if isinstance(a, torch.Tensor) and a.dtype == torch.bfloat16 else a for a in args)
def run(m, slot, shapes, tag=""):
    bad, n, worst = 0, 0, 0.
    for j, s in enumerate(shapes):
        base = make_inputs(slot, s, P, 100 + j)
        for a in (base, half(base)):
            ok, met = check_case(getattr(m, slot), slot, a); n += 1; bad += not ok
            worst = max([worst] + [x.get("rel_l2", 0) for x in met])
            if not ok: print("   FAIL", slot, tag, s, a[0].dtype, met, flush=True)
        del base, a; torch.cuda.empty_cache()
    print(f"{slot:<15} {tag:<40} {n - bad}/{n} ok, worst rel_l2 {worst:.1e}", flush=True); return bad
if __name__ == "__main__":
    m = importlib.import_module(next((a for a in sys.argv[1:] if not a.startswith("-")), "solution"))
    small = torch.cuda.mem_get_info()[1] < 6e9
    bad = 0
    for slot in SPEC:
        big = [s for s in BENCH_SHAPES[slot] if not (small and s == (1, 16384) and slot == "gdn_prefill")]
        if "--configs" not in sys.argv: bad += run(m, slot, CHECK_SHAPES[slot] + big)
        else:
            from kbench_lite import Forced
            for kn in TUNED[slot]:
                t = getattr(m, kn)
                for c in getattr(t, "configs", []):
                    setattr(m, kn, Forced(t, c))
                    bad += run(m, slot, CHECK_SHAPES[slot], f"{kn} {c.kwargs} w{c.num_warps}")
                    setattr(m, kn, t)
    print("ALL OK" if not bad else f"{bad} FAILURES")
