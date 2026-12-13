"""Dev helper: official-style timing (interleaved, cold L2, spin) and correctness for several variants of one slot."""
import math, os, sys, traceback
sys.path[:0] = [os.getcwd(), os.path.join("my_submission"), os.path.join("my_submission", "exp")]
import torch
from gdnbench import baseline_slots, load_dims, model_path
from gdnbench.kernel_bench import LayerParams, SPEC, clone_args, compare, make_inputs, reference_outputs, run_slot
from gdnbench.model import Qwen35
from gdnbench.settings import BENCH_SHAPES, CHECK_SHAPES
from gdnbench.timing import L2Flush, Spin, interleaved
from gdnbench.weights import load_weights
torch.set_grad_enabled(False)
PATH = model_path()
P = LayerParams(Qwen35(load_weights(PATH), load_dims(PATH)))
torch.cuda.empty_cache()


def check(slot, name, fn, shapes=None):
    ok, worst = True, {}
    for s in (shapes or list(CHECK_SHAPES[slot]) + list(BENCH_SHAPES[slot])):
        args = make_inputs(slot, s, P, 1)
        good, m = compare(slot, run_slot(fn, slot, clone_args(args)), reference_outputs(slot, args))
        ok &= bool(good)
        for x in m: worst[x["index"]] = max(worst.get(x["index"], 0), x.get("rel_l2", 9e9) if "error" not in x else 9e9)
        if not good: print(f"   {name} FAIL at {s}: {m}", flush=True)
        del args; torch.cuda.empty_cache()
    print(f"[{slot}] {name}: {'correct' if ok else 'WRONG'} worst rel_l2 {({k: f'{v:.1e}' for k, v in worst.items()})}", flush=True)
    return ok


def race(slot, cands, shapes=None, target_s=1.5, cast=None):
    """cands: {name: fn}. Prints the median ms per shape. First name is the reference for the ratio column."""
    flush, spin, table = L2Flush(), Spin(1.0), {}
    for s in (shapes or BENCH_SHAPES[slot]):
        args = make_inputs(slot, s, P, 0)
        if cast: args = tuple(a.to(cast) if isinstance(a, torch.Tensor) and a.dtype == torch.bfloat16 else a for a in args)
        live = {}
        for n, f in cands.items():
            try: run_slot(f, slot, clone_args(args)); live[n] = f
            except Exception as ex: print(f"   {n} crashed at {s}: {type(ex).__name__}: {str(ex)[:300]}", flush=True)
        ip = SPEC[slot]["inplace"]; keep = [args[i].clone() for i in ip]
        def prep(n, r):
            for i, k in zip(ip, keep): args[i].copy_(k)
        t = interleaved({n: (lambda r, f=f: f(*args)) for n, f in live.items()}, prepare=prep if ip else None,
                        flush=flush, spin=spin, target_s=target_s)
        first = next(iter(live)); base = t[first]["median_ms"]
        for n in live:
            table.setdefault(n, []).append(base / t[n]["median_ms"])
            print(f"[{slot}] {str(s):>12} {n:<34}{t[n]['median_ms']:10.4f} ms   {base / t[n]['median_ms']:6.2f}x vs {first}", flush=True)
        del args; torch.cuda.empty_cache()
    for n, r in table.items():
        print(f"[{slot}] GEOMEAN {n:<34} {math.exp(sum(map(math.log, r)) / len(r)):6.3f}x ({len(r)} shapes)", flush=True)


def regs(jit_fn, label):
    f = getattr(jit_fn, "fn", jit_fn)
    try:
        for c in f.device_caches.values():
            for k in c[0].values(): print(f"   {label}: regs {k.n_regs} spills {k.n_spills}", flush=True)
    except Exception as ex: print("   no stats", label, ex, flush=True)


def section(fn):
    print(f"\n===== {fn.__name__}", flush=True)
    try: fn()
    except Exception: print("SECTION FAILED\n" + traceback.format_exc(), flush=True)
    torch.cuda.empty_cache()


class Forced:
    """Stand-in for an autotuned kernel that always uses one given config (to time each config the official way)."""
    def __init__(self, tuner, cfg): self.k, self.cfg = getattr(tuner, "fn", tuner), cfg
    def __getitem__(self, grid):
        c = self.cfg; g = grid({**c.kwargs, "num_warps": c.num_warps}) if callable(grid) else grid
        return lambda *a, **kw: self.k[g](*a, **kw, **c.kwargs, num_warps=c.num_warps, num_stages=c.num_stages)


def survey(slot, module, kernel_name, shapes=None, target_s=8.0, top=9, configs=None):
    """Time every autotune config of one kernel (others untouched) with cold L2, per bench shape; print the best ones."""
    tuner = getattr(module, kernel_name); best, score = {}, {}
    fn = getattr(module, slot)
    def with_cfg(c):
        def f(*args):
            setattr(module, kernel_name, Forced(tuner, c))
            try: return fn(*args)
            finally: setattr(module, kernel_name, tuner)
        return f
    cands = {str({**c.kwargs, "w": c.num_warps}): with_cfg(c) for c in (configs or tuner.configs)}
    flush, spin = L2Flush(), Spin(0.5)
    for s in (shapes or BENCH_SHAPES[slot]):
        args = make_inputs(slot, s, P, 0); ip = SPEC[slot]["inplace"]; keep = [args[i].clone() for i in ip]
        def prep(n, r):
            for i, k in zip(ip, keep): args[i].copy_(k)
        t = interleaved({n: (lambda r, f=f: f(*args)) for n, f in cands.items()}, prepare=prep if ip else None,
                        flush=flush, spin=spin, target_s=target_s)
        o = sorted(t, key=lambda n: t[n]["median_ms"]); m = t[o[0]]["median_ms"]
        print(f"[{slot}/{kernel_name}] {s}: " + " | ".join(f"{n} {t[n]['median_ms']:.4f} (+{100*(t[n]['median_ms']/m-1):.0f}%)" for n in o[:top]), flush=True)
        for n in t: score[n] = score.get(n, 1.0) * t[n]["median_ms"] / m
        del args; torch.cuda.empty_cache()
    print(f"[{slot}/{kernel_name}] overall (geomean slowdown if ONE config were used everywhere): " +
          " | ".join(f"{n} {v ** (1/len(shapes or BENCH_SHAPES[slot])):.3f}" for n, v in sorted(score.items(), key=lambda kv: kv[1])[:top]), flush=True)
