"""Builds experiment copies of solution.py by text substitution (dev only). make(name, [(old, new), ...]) -> module"""
import importlib.util, os, sys
def src_path():
    for d in ("kernel_lab", "my_submission"):
        if os.path.exists(os.path.join(d, "solution.py")) and os.path.exists(os.path.join(d, "exp")): return os.path.join(d, "solution.py")
def make(name, subs):
    s = open(src_path(), encoding="utf-8").read()
    for a, b in subs:
        assert a in s, a
        s = s.replace(a, b)
    p = os.path.abspath(f"_variant_{name}.py") if "kaggle" in os.getcwd() else os.path.abspath(f"kernel_lab/exp/_variant_{name}.py")
    open(p, "w", encoding="utf-8").write(s)
    spec = importlib.util.spec_from_file_location(f"_variant_{name}", p); m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m; spec.loader.exec_module(m); return m
F = "tl.float32"
SCAN32 = [("S1h = S1.to(DT)", "S1h = S1"), ("S2h = S2.to(DT)", "S2h = S2"), ("vn16 = vn.to(DT)", "vn16 = vn"),
          ("tl.load(w_ptr + rd + kk[None, :])", "tl.load(w_ptr + rd + kk[None, :]).to(tl.float32)"),
          ("tl.load(w_ptr + rd + D2 + kk[None, :])", "tl.load(w_ptr + rd + D2 + kk[None, :]).to(tl.float32)"),
          ("tl.load(qd_ptr + rd + kk[None, :])", "tl.load(qd_ptr + rd + kk[None, :]).to(tl.float32)"),
          ("tl.load(qd_ptr + rd + D2 + kk[None, :])", "tl.load(qd_ptr + rd + D2 + kk[None, :]).to(tl.float32)"),
          ("tl.load(kd_ptr + rd + kk[None, :])", "tl.load(kd_ptr + rd + kk[None, :]).to(tl.float32)"),
          ("tl.load(kd_ptr + rd + D2 + kk[None, :])", "tl.load(kd_ptr + rd + D2 + kk[None, :]).to(tl.float32)"),
          ("BT + rr[None, :])   # [BT, BT]\n", "BT + rr[None, :]).to(tl.float32)\n")]
INV32 = [("return x.to(tl.float32), x", "x = x.to(tl.float32)\n    return x, x")]
FP16 = [("dtype=qkv.dtype)          # scratch", "dtype=torch.float16)          # scratch"), ("qd = torch.empty(rows, D, device=dev, dtype=qkv.dtype)", "qd = torch.empty(rows, D, device=dev, dtype=torch.float16)"),
        ("kd = torch.empty(rows, D, device=dev, dtype=qkv.dtype)", "kd = torch.empty(rows, D, device=dev, dtype=torch.float16)"),
        ("attn = torch.empty(rows, BT, device=dev, dtype=qkv.dtype)", "attn = torch.empty(rows, BT, device=dev, dtype=torch.float16)"),
        ("DT: tl.constexpr = qkv_ptr.dtype.element_ty", "DT: tl.constexpr = tl.float16"),
        ("return x.to(tl.float32), x", "return x.to(tl.float32), x.to(tl.float16)")]
