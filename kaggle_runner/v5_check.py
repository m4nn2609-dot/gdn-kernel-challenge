"""Dev script (not part of the submission): gdn_prefill correctness+speed, per-kernel profile, and whether
Triton's tl.dot uses tensor cores (mma) on this GPU.
Run:  .venv\\Scripts\\python.exe kaggle_runner\\run_on_kaggle.py --script kaggle_runner\\v5_check.py
"""
import os

import subprocess
import sys

sys.path.insert(0, os.getcwd())
import torch  # noqa: E402
import triton  # noqa: E402

print(f"dev script: torch {torch.__version__}, triton {triton.__version__}, "
      f"cc {torch.cuda.get_device_capability()}", flush=True)
r = subprocess.run([sys.executable, "-u", "evaluate.py", "my_submission", "--slots", "gdn_prefill",
                    "--kernels-only", "--quick"])
print("evaluate.py exit code:", r.returncode, flush=True)

# ---- profiler (kaggle_runner/prof_gdn_prefill.py, inlined so it ships with this script) ----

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


def stats(jit_fn, label):
    try:
        for dev_cache in jit_fn.fn.device_caches.values():          # autotuned kernel -> underlying JITFunction
            for kern in dev_cache[0].values():
                print(f"  {label}: regs {kern.n_regs} spills {kern.n_spills}", flush=True)
            break
    except Exception as ex:  # noqa: BLE001
        print(f"  {label}: stats unavailable ({type(ex).__name__})", flush=True)


for B, T in [(1, 4096), (4, 2048)]:
    qkv = torch.randn(B, T, 3 * H * D, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    A_log = torch.randn(H, device="cuda")
    dt_bias = torch.randn(H, device="cuda")
    n = triton.cdiv(T, BT)
    rows = B * H * n * BT
    f16, f32 = dict(device="cuda", dtype=torch.float16), dict(device="cuda", dtype=torch.float32)
    w, qd, kd = (torch.empty(rows, D, **f16) for _ in range(3))
    u = torch.empty(rows, D, **f32)
    attn = torch.empty(rows, BT, **f16)
    tinv = torch.empty(rows, BT, **f32)
    rq, rk, beta, gc = (torch.empty(rows, **f32) for _ in range(4))
    cd = torch.empty(B * H * n, **f32)
    o = torch.empty(B, T, H, D, device="cuda", dtype=torch.bfloat16)
    hs = torch.empty(B * H * n, D, D, **f16)
    vn = torch.empty(rows, D, **f16)
    st = torch.empty(B, H, D, D, **f32)

    def inv():
        sol.gdn_prefill_inv_kernel[(n, B * H)](qkv, a, b, A_log, dt_bias, tinv, attn, rq, rk, beta, gc, cd,
                                               B, T, n, D ** -0.5, H=H, D=D, BT=BT, HB=BT // 2, BDK=32)

    def prep():
        g = lambda meta: (n, B * H, triton.cdiv(D, meta["BD"]))
        sol.gdn_prefill_prep_kernel[g](qkv, tinv, rq, rk, beta, gc, w, u, qd, kd, B, T, n, H=H, D=D, BT=BT)

    def scan():
        g = lambda meta: (B * H, triton.cdiv(D, meta["BV"]))
        sol.gdn_prefill_scan_kernel[g](w, u, kd, cd, hs, vn, st, B, T, n, H=H, D=D, BT=BT)

    def out():
        g = lambda meta: (n, B * H, triton.cdiv(D, meta["BV"]))
        sol.gdn_prefill_out_kernel[g](qd, attn, hs, vn, o, B, T, n, H=H, D=D, BT=BT)

    t_inv, t_prep, t_scan, t_out = bench(inv), bench(prep), bench(scan), bench(out)
    t_all = bench(lambda: sol.gdn_prefill(qkv, a, b, A_log, dt_bias))
    t_ref = bench(lambda: reference.gdn_prefill(qkv, a, b, A_log, dt_bias), reps=3)
    print(f"B={B} T={T}: inv {t_inv:.2f} ms ({sol.gdn_prefill_inv_kernel.best_config}) | "
          f"prep {t_prep:.2f} ms ({sol.gdn_prefill_prep_kernel.best_config}) | "
          f"scan {t_scan:.2f} ms ({sol.gdn_prefill_scan_kernel.best_config}) | "
          f"out {t_out:.2f} ms ({sol.gdn_prefill_out_kernel.best_config}) | "
          f"total {t_all:.2f} ms | reference {t_ref:.2f} ms", flush=True)
    stats(sol.gdn_prefill_inv_kernel, "inv")
    stats(sol.gdn_prefill_prep_kernel, "prep")
    stats(sol.gdn_prefill_scan_kernel, "scan")
    stats(sol.gdn_prefill_out_kernel, "out")

# ---- tensor-core check ----
for name in ("gdn_prefill_inv_kernel", "gdn_prefill_prep_kernel", "gdn_prefill_scan_kernel", "gdn_prefill_out_kernel"):
    fn = getattr(sol, name)
    try:
        for dev_cache in fn.fn.device_caches.values():
            for kern in dev_cache[0].values():
                ptx = kern.asm.get("ptx", "")
                print(f"  {name}: mma in PTX = {'mma.sync' in ptx}, fma count = {ptx.count('fma.rn')}", flush=True)
                break
            break
    except Exception as ex:  # noqa: BLE001
        print(f"  {name}: ptx unavailable ({type(ex).__name__}: {ex})", flush=True)
