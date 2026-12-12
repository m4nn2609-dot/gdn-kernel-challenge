"""Dev helper (laptop only, no GPU or torch needed): compile a Triton kernel for the T4 and print registers, spills and
the instruction mix of its hottest loop.   PYTHONPATH must contain triton."""
import collections, glob, os, re, subprocess, sys, tempfile, warnings
warnings.filterwarnings("ignore")
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

PTXAS = glob.glob(os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas*"))[0]


def comp(fn, types, consts, nw=1, arch=75, label="", dump=None, hot=14, div=("T",)):
    """types: {arg: 'pbf16' | 'pf32' | 'i32' | 'f32'}"""
    sig = {}
    for n in fn.arg_names:
        if n in consts: sig[n] = "constexpr"
        else:
            t = types[n].replace("bf16","BF16").replace("f16","fp16").replace("BF16","bf16").replace("f32","fp32"); sig[n] = ("*" + t[1:]) if t[0] == "p" else t
    src = ASTSource(fn=fn, signature=sig, constexprs=consts,
                    attrs={(i,): [["tt.divisibility", 16]] for i, n in enumerate(fn.arg_names) if n not in consts and (types[n][0] == "p" or n in div)})
    k = triton.compile(src, target=GPUTarget("cuda", arch, 32), options={"num_warps": nw, "num_stages": 1})
    ptx = k.asm["ptx"]; ptx = ptx.decode() if isinstance(ptx, bytes) else ptx
    d = tempfile.mkdtemp(); f = os.path.join(d, "k.ptx"); open(f, "w").write(ptx)
    r = subprocess.run([PTXAS, "-v", "--gpu-name", f"sm_{arch}", f, "-o", os.path.join(d, "k.cubin")], capture_output=True, text=True)
    info = " ".join((r.stdout + r.stderr).split())
    lines = ptx.splitlines(); lab = {}
    best = (0, 0, 0)
    for i, l in enumerate(lines):
        m = re.match(r"\s*(\$\w+):", l)
        if m: lab[m.group(1)] = i
        m = re.search(r"bra(?:\.uni)?\s+(\$\w+)", l)
        if m and m.group(1) in lab and i - lab[m.group(1)] > best[0]: best = (i - lab[m.group(1)], lab[m.group(1)], i)
    ops = collections.Counter()
    for l in lines[best[1]:best[2] + 1]:
        m = re.match(r"\s*(?:@!?%\w+\s+)?([a-z]\w*)((?:\.\w+)*)", l)
        if m and not l.strip().startswith((".", "//", "$", "{", "}", "(", ")")):
            a, b = m.group(1), m.group(2).split(".")[1:]
            ops[a + ("." + b[0] if a in ("ld", "st", "shfl", "bar", "cvt") and b else "") + ("." + b[-1] if a in ("ld", "st", "fma", "mul", "add") and b else "")] += 1
    u = re.search(r"using.*?(?=$|ptxas)", info)
    print(f"{label:<34} loop {sum(ops.values()):5d} instr | {(u.group(0) if u else info[-400:])}\n    {dict(ops.most_common(hot))}", flush=True)
    if dump:
        open(dump + ".ptx", "w").write(ptx)
        t = k.asm.get("ttgir"); open(dump + ".ttgir", "w").write(t if isinstance(t, str) else str(t))
    return k
