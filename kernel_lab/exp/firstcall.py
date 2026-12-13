"""Seconds spent in the first call at each new input size, starting from an EMPTY Triton cache.
Parent mode: firstcall.py mod1 mod2 ... ; each module runs in its own process with its own new cache folder."""
import sys, os, time, subprocess, tempfile, shutil
if sys.argv[1] != "--child":
    for m in sys.argv[1:]:
        d = tempfile.mkdtemp(prefix="tricache_")
        subprocess.run([sys.executable, __file__, "--child", m], env={**os.environ, "TRITON_CACHE_DIR": d})
        shutil.rmtree(d, ignore_errors=True)
    sys.exit()
lab = "kernel_lab" if os.path.isdir("kernel_lab") else "my_submission"      # on Kaggle the lab files ARE my_submission/
sys.path[:0] = [os.getcwd(), lab, lab + "/exp"]
import importlib, torch
m = importlib.import_module(sys.argv[2]); print("loaded", m.__file__, flush=True); H, D, C = 16, 128, 6144
A = torch.rand(H, device="cuda"); db = torch.zeros(H, device="cuda"); cw = torch.randn(C, 4, device="cuda").bfloat16(); nw = torch.ones(D, device="cuda")
r = lambda *s: torch.randn(*s, device="cuda").bfloat16()
tot = 0
for B, T in [(1, 4096), (1, 3000), (2, 700), (8, 512), (3, 77), (6, 450), (16, 100), (24, 9)]:
    t, out = {}, 0
    def go(n, f):
        torch.cuda.synchronize(); a = time.perf_counter(); f(); torch.cuda.synchronize(); t[n] = time.perf_counter() - a
    x, a, b = r(B, T, C), r(B, T, H), r(B, T, H)
    go("conv_p", lambda: m.conv1d_prefill(x, cw)); go("gdn_p", lambda: m.gdn_prefill(x, a, b, A, db))
    y = r(B * T * H, D); go("rms_p", lambda: m.gated_rmsnorm(y, y, nw, 1e-6)); del y
    st, cs = torch.zeros(B, H, D, D, device="cuda"), r(B, C, 4)
    go("conv_d", lambda: m.conv1d_decode(x[:, 0].contiguous(), cs, cw))
    go("gdn_d", lambda: m.gdn_decode(x[:, 0].contiguous(), a[:, 0].contiguous(), b[:, 0].contiguous(), A, db, st))
    z = r(B * H, D); go("rms_d", lambda: m.gated_rmsnorm(z, z, nw, 1e-6))
    tot += sum(t.values())
    print(f"[first call] {sys.argv[2]:<16} B={B:<3} T={T:<5} total {sum(t.values()):6.1f} s   " + " ".join(f"{k}={v:.1f}" for k, v in t.items()), flush=True)
print(f"[first call] {sys.argv[2]} all sizes together: {tot:.1f} s", flush=True)
