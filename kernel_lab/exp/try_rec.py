import sys, os, time
sys.path[:0] = [os.getcwd(), "kernel_lab", "kernel_lab/exp"]
import torch, torch.nn.functional as F
from gdnbench import reference as REF
import rec
from t4asm import capture, report
torch.manual_seed(0)
H, D = 16, 128
def inputs(B, T, dt=torch.bfloat16):
    A = torch.rand(H, device="cuda").mul(15).add(1).log(); db = torch.randn(H, device="cuda") * 2 - 3
    r = lambda *s, sc=1.: (torch.randn(*s, device="cuda") * sc).to(dt)
    return F.silu(r(B, T, 3*H*D, sc=1.5)), r(B, T, H), r(B, T, H), A, db
def err(x, y):
    d = x.float() - y.float(); return f"{(d.norm()/y.float().norm()).item():.1e}/{(d.abs().max()/y.float().abs().max()).item():.1e}"
def ms(fn, n=5):
    fn(); out = []
    for _ in range(n):
        torch.cuda.synchronize(); s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize(); out.append(s.elapsed_time(e))
    return sorted(out)[n//2]
if __name__ == "__main__":
    small, big = inputs(2, 37), inputs(1, 1024)
    ro, rs = REF.gdn_prefill(*small)
    for cfg in [dict(RI=16,CI=8,RO=8,CO=4), dict(RI=16,CI=4,RO=8,CO=4), dict(RI=8,CI=8,RO=16,CO=2), dict(RI=8,CI=8,RO=16,CO=4,nw=2)]:
        try:
            with capture(rec.rec_kernel) as cap: o, s = rec.rec_prefill(*small, **cfg)
            print(cfg, "o", err(o, ro), "S", err(s, rs), "local ms", round(ms(lambda: rec.rec_prefill(*big, **cfg)), 2), flush=True)
            report(cap[:1], str(cfg), dump="kernel_lab/exp/dump_%d_%d.ptx" % (cfg["RI"], cfg["CI"]))
        except Exception as ex:
            import traceback; traceback.print_exc()
