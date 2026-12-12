"""Dev helper: cross-compile a Triton kernel for the T4 (sm_75) on any machine and report registers/spills/instructions.
Usage: with capture(kernel) as cap: <launch it once locally>;  report(cap, "label")"""
import collections, contextlib, glob, os, re, subprocess, tempfile
import triton
from triton.backends.compiler import GPUTarget


def ptxas():
    root = os.path.dirname(triton.__file__)
    return [p for p in glob.glob(os.path.join(root, "backends", "nvidia", "bin", "ptxas*"))][0]


@contextlib.contextmanager
def capture(jit_fn):
    got, orig = [], jit_fn.compile

    def wrapped(src, target=None, options=None, **kw):
        got.append((src, options if options is not None else kw.get("_env_vars")))
        return orig(src, target=target, options=options, **kw)
    jit_fn.compile = wrapped
    try:
        yield got
    finally:
        jit_fn.compile = orig


def report(got, label, arch=75, dump=None):
    for src, options in got:
        k = triton.compile(src, target=GPUTarget("cuda", arch, 32), options=dict(options) if isinstance(options, dict) else vars(options))
        ptx = k.asm["ptx"]
        if isinstance(ptx, bytes): ptx = ptx.decode()
        d = tempfile.mkdtemp()
        f = os.path.join(d, "k.ptx"); open(f, "w").write(ptx)
        r = subprocess.run([ptxas(), "-v", f"--gpu-name=sm_{arch}", f, "-o", os.path.join(d, "k.cubin")], capture_output=True, text=True)
        info = r.stdout + r.stderr
        regs = re.search(r"using (\d+) registers, (\d+) stack, (\d+) bytes smem", info)
        sp = re.search(r"spills? .*|Function properties.*", info)
        # instruction mix of the hottest loop = biggest span between a label and a backward branch to it
        lines = ptx.splitlines()
        lab = {m.group(1): i for i, l in enumerate(lines) if (m := re.match(r"\s*(\$\w+):", l))}
        best = (0, 0, 0)
        for i, l in enumerate(lines):
            m = re.search(r"bra(?:\.uni)?\s+(\$\w+)", l)
            if m and m.group(1) in lab and lab[m.group(1)] < i:
                j = lab[m.group(1)]
                if i - j > best[0]: best = (i - j, j, i)
        ops = collections.Counter()
        for l in lines[best[1]:best[2] + 1]:
            m = re.match(r"\s*(?:@!?%\w+\s+)?([a-z][\w]*)\.?([\w.]*)", l)
            if m and not l.strip().startswith((".", "//", "$", "{", "}", "(", ")")): ops[m.group(1) + ("." + m.group(2).split(".")[0] if m.group(1) in ("ld", "st", "fma", "mul", "add", "shfl", "bar") else "")] += 1
        print(f"[sm_{arch}] {label}: regs/stack/smem {regs.groups() if regs else info[-300:]}  loop {sum(ops.values())} instr: {dict(ops.most_common(14))}", flush=True)
        if dump: open(dump, "w").write(ptx)
        if dump:
            for s in ("ttgir",):
                if s in k.asm: open(dump + "." + s, "w").write(k.asm[s] if isinstance(k.asm[s], str) else str(k.asm[s]))
