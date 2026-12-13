"""8-bit weights for decode at batch 1: is the matrix-vector product faster than cuBLAS fp16, and how big is the error?
Usage: int8_test.py            (synthetic matrices with the model's shapes; needs no model)"""
import os, sys
sys.path[:0] = [os.getcwd()]
import torch, torch.nn.functional as F, triton, triton.language as tl
from gdnbench.timing import L2Flush, Spin, interleaved
torch.set_grad_enabled(False)
GROUP = 32


def quantize(W):
    """W [R, C] -> int8 [R, C] and one bf16 scale per 32 neighbouring weights of a row [R, C/32]."""
    R, C = W.shape
    q = torch.empty(R, C, dtype=torch.int8, device=W.device)
    s = torch.empty(R, C // GROUP, dtype=torch.bfloat16, device=W.device)
    for i in range(0, R, 16384):                                  # in slices: the LM head is big
        g = W[i:i + 16384].float().view(-1, C // GROUP, GROUP)
        sc = (g.abs().amax(-1) / 127).clamp_min(1e-30).to(torch.bfloat16)
        s[i:i + 16384] = sc
        q[i:i + 16384] = (g / sc.float()[..., None]).round().clamp(-127, 127).to(torch.int8).view(-1, C)
    return q, s


@triton.jit
def gemv8_kernel(x_ptr, q_ptr, s_ptr, y_ptr, R, C: tl.constexpr, ROWS: tl.constexpr, SEG: tl.constexpr, GROUP: tl.constexpr):
    """y = W x. One program = ROWS rows, read in strips of SEG columns (C need not be a power of 2, SEG must be)."""
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    m = r < R
    g = tl.arange(0, SEG // GROUP)
    c = g[:, None] * GROUP + tl.arange(0, GROUP)[None, :]                      # [groups, 32] columns of a strip
    y = tl.zeros([ROWS], dtype=tl.float32)
    for k in tl.static_range(C // SEG):
        w = tl.load(q_ptr + r[:, None, None] * C + k * SEG + c[None, :, :], mask=m[:, None, None], other=0)
        s = tl.load(s_ptr + r[:, None] * (C // GROUP) + k * (SEG // GROUP) + g[None, :], mask=m[:, None], other=0.0)
        x = tl.load(x_ptr + k * SEG + c).to(tl.float32)
        y += tl.sum(tl.sum(w.to(tl.float32) * x[None, :, :], axis=2) * s.to(tl.float32), axis=1)
    tl.store(y_ptr + r, y.to(y_ptr.dtype.element_ty), mask=m)


def gemv8(x, qs, rows, warps, seg=512):
    q, s = qs
    R, C = q.shape
    y = torch.empty(1, R, device=x.device, dtype=x.dtype)
    gemv8_kernel[(triton.cdiv(R, rows),)](x, q, s, y, R, C=C, ROWS=rows, SEG=seg, GROUP=GROUP, num_warps=warps)
    return y


if __name__ == "__main__":
    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0), flush=True)
    flush, spin = L2Flush(), Spin(1.0)
    for R, C in [(7168, 1024), (8224, 1024), (1024, 2048), (1024, 3584), (248320, 1024)]:
        W = (torch.randn(R, C, device="cuda") * 0.03).half(); qs = quantize(W); x = torch.randn(1, C, device="cuda").half()
        ref = F.linear(x.float(), W.float())
        e = lambda y: float((y.float() - ref).norm() / ref.norm())
        c = {"fp16 cuBLAS": lambda r: F.linear(x, W)}
        for seg in (256, 512):
            for rows, w in ((1, 1), (2, 1), (4, 1), (8, 1), (8, 2), (16, 2), (16, 4), (32, 4), (32, 8)):
                c[f"int8 rows{rows} w{w} seg{seg}"] = lambda r, rows=rows, w=w, seg=seg: gemv8(x, qs, rows, w, seg)
        for f in c.values(): f(0)
        t = interleaved(c, flush=flush, spin=spin, target_s=6.0)
        base = t["fp16 cuBLAS"]["median_ms"]
        print(f"[{R}x{C}] fp16 {base:.4f} ms ({R*C*2/base/1e6:.0f} GB/s) err fp16 {e(F.linear(x, W)):.1e} int8 {e(gemv8(x, qs, 8, 2)):.1e} | " +
              " | ".join(f"{n[5:]} {v['median_ms']:.4f} {base/v['median_ms']:.2f}x" for n, v in sorted(t.items(), key=lambda kv: kv[1]["median_ms"]) if n != "fp16 cuBLAS"), flush=True)
        del W, qs; torch.cuda.empty_cache()
