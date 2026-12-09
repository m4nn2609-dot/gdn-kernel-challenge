"""Dev profiling (not part of the submission): time gdn_prefill's prep and scan kernels separately on Kaggle."""
import sys

import torch
import triton

sys.path.insert(0, "my_submission")
import solution as sol  # noqa: E402
from gdnbench import reference  # noqa: E402

H, D, BT = 16, 128, 32
torch.manual_seed(0)


def bench(fn, reps=10):
    fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


for B, T in [(1, 4096), (4, 2048)]:
    qkv = torch.randn(B, T, 3 * H * D, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    A_log = torch.randn(H, device="cuda")
    dt_bias = torch.randn(H, device="cuda")
    n = triton.cdiv(T, BT)
    rows = B * H * n * BT
    w = torch.empty(rows, D, device="cuda", dtype=torch.float16)
    u = torch.empty(rows, D, device="cuda")
    qd = torch.empty(rows, D, device="cuda", dtype=torch.float16)
    kd = torch.empty(rows, D, device="cuda", dtype=torch.float16)
    attn = torch.empty(rows, BT, device="cuda", dtype=torch.float16)
    cd = torch.empty(B * H * n, device="cuda")
    o = torch.empty(B, T, H, D, device="cuda", dtype=torch.bfloat16)
    st = torch.empty(B, H, D, D, device="cuda")

    def prep(nw=4):
        return sol.gdn_prefill_prep_kernel[(n, B * H)](qkv, a, b, A_log, dt_bias, w, u, qd, kd, attn, cd, T, n, D ** -0.5,
                                                H=H, D=D, BT=BT, num_warps=nw, num_stages=1)

    def scan():
        grid = lambda meta: (B * H, triton.cdiv(D, meta["BV"]))
        sol.gdn_prefill_scan_kernel[grid](w, u, qd, kd, attn, cd, o, st, B, T, n, H=H, D=D, BT=BT)

    t_prep = {nw: bench(lambda: prep(nw)) for nw in (1, 2, 4, 8)}
    t_scan = bench(scan)
    t_ref = bench(lambda: reference.gdn_prefill(qkv, a, b, A_log, dt_bias), reps=3)
    print(f"B={B} T={T}: prep by num_warps {t_prep} ms | scan {t_scan:.2f} ms ({sol.gdn_prefill_scan_kernel.best_config})"
          f" | reference {t_ref:.2f} ms", flush=True)
    try:
        kern = prep(4)
        print("prep kernel (4 warps): regs", kern.n_regs, "spills", kern.n_spills, flush=True)
    except Exception as ex:  # noqa: BLE001
        print("could not read kernel stats:", ex, flush=True)
