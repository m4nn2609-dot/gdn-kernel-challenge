"""Recurrent prefill, second layout: tile [RO, CO, R2, 8, CI]; each thread owns an (R2*8 rows) x (CI cols) patch."""
try:
    import torch
except ImportError:
    torch = None
import triton
import triton.language as tl
from rec import stats_kernel


@triton.jit
def rec2_kernel(qkv_ptr, s_ptr, o_ptr, state_ptr, B, T,
                H: tl.constexpr, D: tl.constexpr, RO: tl.constexpr, CO: tl.constexpr, R2: tl.constexpr, CI: tl.constexpr,
                PF: tl.constexpr, WIDE: tl.constexpr):
    bh = tl.program_id(1)
    seq = bh // H
    h = bh % H
    ro = tl.arange(0, RO)[:, None, None, None, None]
    co = tl.arange(0, CO)[None, :, None, None, None]
    r2 = tl.arange(0, R2)[None, None, :, None, None]
    ri = tl.arange(0, 8)[None, None, None, :, None]
    ci = tl.arange(0, CI)[None, None, None, None, :]
    rows = (ro + r2 * RO) * 8 + ri + 0 * co                       # [RO, CO, R2, 8, 1]
    c0 = tl.program_id(0) * (CI * CO)
    cols = c0 + co * CI + ci + 0 * ro                             # [RO, CO, 1, 1, CI]   (same for every RO)
    ocols = cols if WIDE else c0 + co * CI + ci
    S = tl.zeros([RO, CO, R2, 8, CI], dtype=tl.float32)
    C: tl.constexpr = 3 * H * D
    base = qkv_ptr + seq.to(tl.int64) * T * C + h * D
    sb = s_ptr + bh.to(tl.int64) * T * 8
    ob = o_ptr + seq.to(tl.int64) * T * (H * D) + h * D
    if PF:
        nq = tl.load(base + rows)
        nk = tl.load(base + H * D + rows)
        nv = tl.load(base + 2 * H * D + cols)
    for t in range(0, T):
        if PF:
            q = nq.to(tl.float32)
            k = nk.to(tl.float32)
            v = nv.to(tl.float32)
            tn = tl.minimum(t + 1, T - 1).to(tl.int64) * C
            nq = tl.load(base + tn + rows)
            nk = tl.load(base + tn + H * D + rows)
            nv = tl.load(base + tn + 2 * H * D + cols)
        else:
            tn = t.to(tl.int64) * C
            q = tl.load(base + tn + rows).to(tl.float32)
            k = tl.load(base + tn + H * D + rows).to(tl.float32)
            v = tl.load(base + tn + 2 * H * D + cols).to(tl.float32)
        gamma = tl.load(sb + t * 8 + 0)
        rk = tl.load(sb + t * 8 + 1)
        rkb = tl.load(sb + t * 8 + 2)
        rq = tl.load(sb + t * 8 + 3)
        kqr = tl.load(sb + t * 8 + 4)
        sk = tl.sum(tl.sum(S * k, axis=3, keep_dims=True), axis=2, keep_dims=True)    # in-thread part
        sq = tl.sum(tl.sum(S * q, axis=3, keep_dims=True), axis=2, keep_dims=True)
        sk = tl.sum(sk, axis=0, keep_dims=True)                                       # across the RO threads
        sq = tl.sum(sq, axis=0, keep_dims=True)
        d = (v - (gamma * rk) * sk) * rkb
        S = S * gamma + k * d
        o = (gamma * rq) * sq + kqr * d
        tl.store(ob + t.to(tl.int64) * (H * D) + ocols, o.to(o_ptr.dtype.element_ty))
    tl.store(state_ptr + bh.to(tl.int64) * D * D + rows * D + cols, S)


def rec2_prefill(qkv, a, b, A_log, dt_bias, RO=8, CO=4, R2=2, CI=8, PF=True, WIDE=True, nw=1):
    B, T, C = qkv.shape
    H = A_log.numel(); D = C // (3 * H)
    s = torch.empty(B * H * T, 8, device=qkv.device, dtype=torch.float32)
    stats_kernel[(B, triton.cdiv(T, 4), H)](qkv, a, b, A_log, dt_bias, s, B, T, D ** -0.5, H=H, D=D, NT=4, num_warps=1)
    o = torch.empty(B, T, H, D, device=qkv.device, dtype=qkv.dtype)
    st = torch.empty(B, H, D, D, device=qkv.device, dtype=torch.float32)
    rec2_kernel[(D // (CI * CO), B * H)](qkv, s, o, st, B, T, H=H, D=D, RO=RO, CO=CO, R2=R2, CI=CI, PF=PF, WIDE=WIDE,
                                         num_warps=nw, num_stages=1)
    return o, st
