"""Which configs win on this laptop's RTX 3050 (Ampere, has tensor cores = a stand-in for 'newer GPU')? Synthetic params."""
import sys, os
sys.path[:0] = [os.getcwd(), "kernel_lab", "kernel_lab/exp"]
import torch, triton, importlib
from localcheck import P
from kbench_lite import Forced
from gdnbench.kernel_bench import make_inputs, run_slot, SPEC
from gdnbench.timing import L2Flush, Spin, interleaved
C = triton.Config
def survey(slot, m, kn, shapes, target_s=4.0, configs=None, top=9):
    t = getattr(m, kn); fn = getattr(m, slot); flush, spin = L2Flush(), Spin(.5)
    def w(c):
        def f(*a):
            setattr(m, kn, Forced(t, c))
            try: return fn(*a)
            finally: setattr(m, kn, t)
        return f
    cands = {str({**c.kwargs, "w": c.num_warps}): w(c) for c in (configs or t.configs)}
    for s in shapes:
        args = make_inputs(slot, s, P, 0); ip = SPEC[slot]["inplace"]; keep = [args[i].clone() for i in ip]
        def prep(n, r):
            for i, k in zip(ip, keep): args[i].copy_(k)
        r = interleaved({n: (lambda rep, f=f: f(*args)) for n, f in cands.items()}, prepare=prep if ip else None, flush=flush, spin=spin, target_s=target_s)
        o = sorted(r, key=lambda n: r[n]["median_ms"]); b = r[o[0]]["median_ms"]
        print(f"[{kn}] {s}: " + " | ".join(f"{n} {r[n]['median_ms']:.4f} (+{100*(r[n]['median_ms']/b-1):.0f}%)" for n in o[:top]), flush=True)
        del args, keep; torch.cuda.empty_cache()
if __name__ == "__main__":
    m = importlib.import_module("solution")
    pre = [(1, 64), (1, 512), (8, 512), (1, 4096), (4, 2048)]; B = [1, 8, 32, 64, 256]
    survey("gdn_prefill", m, "gdn_prefill_scan_kernel", pre)
    survey("gdn_prefill", m, "gdn_prefill_prep_kernel", pre, configs=[C({"BD": b}, num_warps=w, num_stages=1) for b in (32, 64, 128) for w in (2, 4, 8)])
    survey("gdn_prefill", m, "gdn_prefill_inv_kernel", pre)
    survey("conv1d_prefill", m, "conv1d_prefill_kernel", pre)
    survey("conv1d_decode", m, "conv1d_decode_kernel", B); survey("gdn_decode", m, "gdn_decode_kernel", B)
    survey("gated_rmsnorm", m, "my_kernel", [16, 512, 4096, 65536, 262144])
