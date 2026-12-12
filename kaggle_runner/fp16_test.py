"""Dev script (not part of the submission): is fp16 worth it for the backbone on this GPU, and where does time go?
  1. F.linear in bf16 / fp16 / fp32 at the model's real shapes
  2. breakdown of one baseline prefill (linear / attention / slots / rest), and the largest activation seen
  3. one decode step: wall time vs time the GPU is actually busy, and the number of GPU kernels
  4. the whole base model cast to fp16: speed and top-1 agreement with the bf16 base model
  5. gdn_prefill scan: num_stages 1 vs 2 with everything else fixed (does it matter on a T4?)
  6. evaluate.py on gdn_prefill + gdn_decode as they are now
Run:  .venv\\Scripts\\python.exe kaggle_runner\\run_on_kaggle.py --script kaggle_runner\\fp16_test.py
"""
import os
import statistics
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.getcwd())
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import triton  # noqa: E402
from torch.overrides import TorchFunctionMode  # noqa: E402

from gdnbench import baseline_slots, load_dims, load_submission, model_path  # noqa: E402
from gdnbench.backbone import SlotBackbone  # noqa: E402
from gdnbench.e2e_bench import check_top1, eval_token_ids, load_test_set, run_scenario  # noqa: E402
from gdnbench.settings import E2E_SCENARIOS  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

torch.set_grad_enabled(False)
print(f"dev script: torch {torch.__version__}, triton {triton.__version__}, "
      f"{torch.cuda.get_device_name(0)} cc {torch.cuda.get_device_capability()}", flush=True)


def section(fn):
    print(f"\n===== {fn.__doc__}", flush=True)
    try:
        fn()
    except Exception:  # noqa: BLE001   one broken section must not waste the whole Kaggle run
        print("SECTION FAILED\n" + traceback.format_exc(), flush=True)
    torch.cuda.empty_cache()


def gpu_ms(fn, reps=9, warm=2):
    for _ in range(warm):
        fn()
    out = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        fn()
        e.record()
        e.synchronize()
        out.append(s.elapsed_time(e))
    return statistics.median(out)


def gemm():
    """1. F.linear: bf16 vs fp16 vs fp32 (median ms)"""
    for label, rows, din, dout in [("mlp up, prefill", 4096, 1024, 3584), ("mlp down, prefill", 4096, 3584, 1024),
                                   ("gdn qkv, prefill", 4096, 1024, 6144), ("mlp up, decode b32", 32, 1024, 3584),
                                   ("mlp up, decode b1", 1, 1024, 3584), ("lm head, b32", 32, 1024, 248320),
                                   ("lm head, b1", 1, 1024, 248320)]:
        t = {}
        for name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32)):
            x = torch.randn(1, rows, din, device="cuda").to(dt)
            w = (torch.randn(dout, din, device="cuda") * 0.02).to(dt)
            t[name] = gpu_ms(lambda: F.linear(x, w))
            del x, w
        print(f"{label:<20} bf16 {t['bf16']:9.3f}  fp16 {t['fp16']:9.3f}  fp32 {t['fp32']:9.3f}   "
              f"bf16/fp16 = {t['bf16'] / t['fp16']:.2f}x", flush=True)


path = model_path()
dims = load_dims(path)
weights = load_weights(path)
base = SlotBackbone(weights, dims, baseline_slots())


class Meter(TorchFunctionMode):
    """Times every F.linear / SDPA call with CUDA events and tracks the largest |value| going in and out."""

    def __init__(self, track_max=False):
        super().__init__()
        self.ev, self.track_max, self.max = [], track_max, {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        kind = {F.linear: "linear", F.scaled_dot_product_attention: "attention"}.get(func)
        if kind is None:
            return func(*args, **kwargs)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        out = func(*args, **kwargs)
        e.record()
        self.ev.append((kind, s, e))
        if self.track_max:
            for tag, x in ((kind + " in", args[0]), (kind + " out", out)):
                self.max[tag] = max(self.max.get(tag, 0.0), x.float().abs().max().item())
        return out


def breakdown():
    """2. baseline prefill 1x4096: where the GPU time goes, and the largest activation (fp16 limit is 65504)"""
    ids = eval_token_ids(1, 4096)
    base.prefill(ids, 4096)
    slots, ev = base.slots, []

    class Timed:
        def __getattr__(self, name):
            fn = getattr(slots, name)

            def run(*a):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                r = fn(*a)
                e.record()
                ev.append(("slot " + name, s, e))
                return r
            return run

    base.slots = Timed()
    try:
        # the slots are timed as a whole; the meter only sees the linears / attention outside them
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with Meter() as m:
            torch.cuda.synchronize()
            s.record()
            base.prefill(ids, 4096)
            e.record()
        torch.cuda.synchronize()
        total, agg = s.elapsed_time(e), {}
        for kind, a, b in m.ev + ev:
            agg[kind] = agg.get(kind, 0.0) + a.elapsed_time(b)
        agg["rest (norms, silu, adds, ...)"] = total - sum(agg.values())
        print(f"total {total:.1f} ms", flush=True)
        for k, v in sorted(agg.items(), key=lambda kv: -kv[1]):
            print(f"  {k:<32}{v:9.1f} ms  {100 * v / total:5.1f}%", flush=True)
        with Meter(track_max=True) as m:
            base.prefill(ids, 4096)
        print("largest |activation|:", {k: round(v, 1) for k, v in m.max.items()}, flush=True)
    finally:
        base.slots = slots


def decode_launches():
    """3. one decode step (b1, ctx 512): wall time vs GPU busy time"""
    from torch.profiler import ProfilerActivity, profile
    sub = load_submission("my_submission")
    mine = SlotBackbone(weights, dims, sub.slots)
    for name, bb in (("baseline", base), ("submission", mine)):
        ids = eval_token_ids(1, 512)
        bb.prefill(ids, 560)
        for i in range(8):
            bb.decode(ids[:, i])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(16):
            bb.decode(ids[:, i])
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) / 16 * 1e3
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            bb.decode(ids[:, 0])
            torch.cuda.synchronize()
        g = [x for x in p.events() if str(x.device_type).upper().endswith("CUDA")]
        busy = sum(x.time_range.elapsed_us() for x in g) / 1e3
        print(f"{name:<11} wall {wall:7.2f} ms/step   GPU busy {busy:7.2f} ms   GPU events {len(g)}", flush=True)
        bb.cache = None


def whole_model_fp16():
    """4. the whole base model cast to fp16 (naive: residual stream in fp16 too, baseline slots)"""
    half = SlotBackbone({k: v.half() for k, v in weights.items()}, dims, baseline_slots())
    for sc in E2E_SCENARIOS:
        t = {}
        for name, bb in (("bf16", base), ("fp16", half)):
            run_scenario(bb, sc, seed=1000)
            t[name] = statistics.median(run_scenario(bb, sc, seed=s) for s in range(3))
            bb.cache = None
            torch.cuda.empty_cache()
        print(f"{sc['name']:<20} bf16 {t['bf16']:9.2f} ms   fp16 {t['fp16']:9.2f} ms   {t['bf16'] / t['fp16']:.2f}x", flush=True)
    r = check_top1(base, half, load_test_set(), dims.vocab)
    print("fp16 vs bf16 base model:", {k: v for k, v in r.items() if not isinstance(v, (list, dict))}, flush=True)


def stages():
    """5. gdn_prefill scan kernel, BV=16, 8 warps: num_stages 1 vs 2 (interleaved, same inputs)"""
    sys.path.insert(0, "my_submission")
    import solution as sol
    H, D, BT, B, T = 16, 128, 32, 1, 4096
    n = T // BT
    rows = B * H * n * BT
    f16, f32 = dict(device="cuda", dtype=torch.float16), dict(device="cuda", dtype=torch.float32)
    w, qd, kd = (torch.randn(rows, D, **f16) * 0.05 for _ in range(3))
    u, attn, cd = torch.randn(rows, D, **f32), torch.randn(rows, BT, **f16) * 0.05, torch.full((B * H * n,), 0.9, **f32)
    o, st = torch.empty(B, T, H, D, device="cuda", dtype=torch.bfloat16), torch.empty(B, H, D, D, **f32)

    def scan(s):
        return sol.gdn_prefill_scan_kernel.fn[(B * H, D // 16)](w, u, qd, kd, attn, cd, o, st, B, T, n, H=H, D=D, BT=BT,
                                                                BV=16, num_warps=8, num_stages=s)
    t = {1: [], 2: []}
    for _ in range(5):
        for s in (1, 2):
            t[s].append(gpu_ms(lambda: scan(s), reps=5))
    print({f"num_stages={s}": round(statistics.median(v), 3) for s, v in t.items()}, flush=True)
    try:
        a, b = scan(1), scan(2)
        print("regs/spills:", (a.n_regs, a.n_spills), (b.n_regs, b.n_spills), flush=True)
    except Exception as ex:  # noqa: BLE001
        print("kernel stats unavailable:", type(ex).__name__, flush=True)


for f in (gemm, breakdown, decode_launches, whole_model_fp16, stages):
    section(f)
del base, weights
torch.cuda.empty_cache()
print("\n===== 6. evaluate.py: gdn_prefill, gdn_decode", flush=True)
r = subprocess.run([sys.executable, "-u", "evaluate.py", "my_submission", "--slots", "gdn_prefill,gdn_decode",
                    "--kernels-only", "--quick"])
print("evaluate.py exit code:", r.returncode, flush=True)
