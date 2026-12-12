"""Recurrent prefill, two tokens per loop step (same thread patch layout as rec2)."""
try:
    import torch
except ImportError:
    torch = None
import triton
import triton.language as tl


@triton.jit
def stats3_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, s_ptr, B, T, NP, scale,
                  H: tl.constexpr, D: tl.constexpr, P: tl.constexpr):
    """P token pairs of one (sequence, head) -> 16 scalars per pair."""
    seq = tl.program_id(0)
    h = tl.program_id(2)
    p = tl.program_id(1) * P + tl.arange(0, P)
    cols = tl.arange(0, D)
    base = qkv_ptr + seq.to(tl.int64) * T * (3 * H * D) + h * D
    t1 = 2 * p
    t2 = t1 + 1
    m1 = t1 < T
    m2 = t2 < T
    o1 = t1.to(tl.int64)[:, None] * (3 * H * D) + cols[None, :]
    o2 = o1 + 3 * H * D
    q1 = tl.load(base + o1, mask=m1[:, None], other=0.0).to(tl.float32)
    k1 = tl.load(base + H * D + o1, mask=m1[:, None], other=0.0).to(tl.float32)
    q2 = tl.load(base + o2, mask=m2[:, None], other=0.0).to(tl.float32)
    k2 = tl.load(base + H * D + o2, mask=m2[:, None], other=0.0).to(tl.float32)
    rq1 = tl.rsqrt(tl.sum(q1 * q1, axis=1) + 1e-6) * scale
    rk1 = tl.rsqrt(tl.sum(k1 * k1, axis=1) + 1e-6)
    rq2 = tl.rsqrt(tl.sum(q2 * q2, axis=1) + 1e-6) * scale
    rk2 = tl.rsqrt(tl.sum(k2 * k2, axis=1) + 1e-6)
    kq1 = tl.sum(k1 * q1, axis=1) * rk1 * rq1
    kq2 = tl.sum(k2 * q2, axis=1) * rk2 * rq2
    kk12 = tl.sum(k1 * k2, axis=1) * rk1 * rk2
    kq12 = tl.sum(k1 * q2, axis=1) * rk1 * rq2
    nA = -tl.exp(tl.load(alog_ptr + h))
    dtb = tl.load(dtb_ptr + h)
    ab = (seq * T + t1) * H + h
    x1 = tl.load(a_ptr + ab, mask=m1, other=0.0).to(tl.float32) + dtb
    x2 = tl.load(a_ptr + ab + H, mask=m2, other=0.0).to(tl.float32) + dtb
    g1 = tl.where(m1, tl.exp(nA * tl.where(x1 > 20.0, x1, tl.log(1.0 + tl.exp(x1)))), 1.0)
    g2 = tl.where(m2, tl.exp(nA * tl.where(x2 > 20.0, x2, tl.log(1.0 + tl.exp(x2)))), 1.0)
    b1 = tl.where(m1, tl.sigmoid(tl.load(b_ptr + ab, mask=m1, other=0.0).to(tl.float32)), 0.0)
    b2 = tl.where(m2, tl.sigmoid(tl.load(b_ptr + ab + H, mask=m2, other=0.0).to(tl.float32)), 0.0)
    out = s_ptr + ((seq * H + h).to(tl.int64) * NP + p) * 16
    mp = p < NP
    # d1 = b1 v1 - c1 sk1 ; o1 = e1 sq1 + kq1 d1 ; d2 = b2 v2 - c2 sk2 - f2 d1 ; o2 = e2 sq2 + h2 d1 + kq2 d2
    # S  = G S + k1 (r1 d1) + k2 (r2 d2)          (k = raw, rk = its norm factor)
    tl.store(out + 0, g1 * g2, mask=mp)
    tl.store(out + 1, b1, mask=mp)
    tl.store(out + 2, b1 * g1 * rk1, mask=mp)
    tl.store(out + 3, g1 * rq1, mask=mp)
    tl.store(out + 4, kq1, mask=mp)
    tl.store(out + 5, b2, mask=mp)
    tl.store(out + 6, b2 * g1 * g2 * rk2, mask=mp)
    tl.store(out + 7, b2 * g2 * kk12, mask=mp)
    tl.store(out + 8, g1 * g2 * rq2, mask=mp)
    tl.store(out + 9, g2 * kq12, mask=mp)
    tl.store(out + 10, kq2, mask=mp)
    tl.store(out + 11, g2 * rk1, mask=mp)
    tl.store(out + 12, rk2, mask=mp)


@triton.jit
def rec3_kernel(qkv_ptr, s_ptr, o_ptr, state_ptr, B, T, NP,
                H: tl.constexpr, D: tl.constexpr, RO: tl.constexpr, CO: tl.constexpr, R2: tl.constexpr, CI: tl.constexpr):
    bh = tl.program_id(1)
    seq = bh // H
    h = bh % H
    ro = tl.arange(0, RO)[:, None, None, None, None]
    co = tl.arange(0, CO)[None, :, None, None, None]
    r2 = tl.arange(0, R2)[None, None, :, None, None]
    ri = tl.arange(0, 8)[None, None, None, :, None]
    ci = tl.arange(0, CI)[None, None, None, None, :]
    rows = (ro + r2 * RO) * 8 + ri + 0 * co
    cols = tl.program_id(0) * (CI * CO) + co * CI + ci + 0 * ro
    S = tl.zeros([RO, CO, R2, 8, CI], dtype=tl.float32)
    C: tl.constexpr = 3 * H * D
    HD: tl.constexpr = H * D
    base = qkv_ptr + seq.to(tl.int64) * T * C + h * D
    ob = o_ptr + seq.to(tl.int64) * T * HD + h * D
    for p in range(0, NP):
        sp = s_ptr + (bh.to(tl.int64) * NP + p) * 16
        ip = base + (2 * p).to(tl.int64) * C
        op = ob + (2 * p).to(tl.int64) * HD + cols
        m2 = 2 * p + 1 < T
        k1 = tl.load(ip + HD + rows).to(tl.float32)
        q1 = tl.load(ip + rows).to(tl.float32)
        k2 = tl.load(ip + C + HD + rows, mask=m2, other=0.0).to(tl.float32)
        q2 = tl.load(ip + C + rows, mask=m2, other=0.0).to(tl.float32)
        sk1 = tl.sum(tl.sum(tl.sum(S * k1, axis=3, keep_dims=True), axis=2, keep_dims=True), axis=0, keep_dims=True)
        sq1 = tl.sum(tl.sum(tl.sum(S * q1, axis=3, keep_dims=True), axis=2, keep_dims=True), axis=0, keep_dims=True)
        sk2 = tl.sum(tl.sum(tl.sum(S * k2, axis=3, keep_dims=True), axis=2, keep_dims=True), axis=0, keep_dims=True)
        sq2 = tl.sum(tl.sum(tl.sum(S * q2, axis=3, keep_dims=True), axis=2, keep_dims=True), axis=0, keep_dims=True)
        v1 = tl.load(ip + 2 * HD + cols).to(tl.float32)
        v2 = tl.load(ip + C + 2 * HD + cols, mask=m2, other=0.0).to(tl.float32)
        d1 = tl.load(sp + 1) * v1 - tl.load(sp + 2) * sk1
        o1 = tl.load(sp + 3) * sq1 + tl.load(sp + 4) * d1
        d2 = tl.load(sp + 5) * v2 - tl.load(sp + 6) * sk2 - tl.load(sp + 7) * d1
        o2 = tl.load(sp + 8) * sq2 + tl.load(sp + 9) * d1 + tl.load(sp + 10) * d2
        S = S * tl.load(sp) + k1 * (tl.load(sp + 11) * d1) + k2 * (tl.load(sp + 12) * d2)
        tl.store(op, o1.to(o_ptr.dtype.element_ty))
        tl.store(op + HD, o2.to(o_ptr.dtype.element_ty), mask=m2)
    tl.store(state_ptr + bh.to(tl.int64) * D * D + rows * D + cols, S)


def rec3_prefill(qkv, a, b, A_log, dt_bias, RO=16, CO=2, R2=1, CI=4, P=2):
    B, T, C = qkv.shape
    H = A_log.numel(); D = C // (3 * H)
    NP = triton.cdiv(T, 2)
    s = torch.empty(B * H * NP, 16, device=qkv.device, dtype=torch.float32)
    stats3_kernel[(B, triton.cdiv(NP, P), H)](qkv, a, b, A_log, dt_bias, s, B, T, NP, D ** -0.5, H=H, D=D, P=P, num_warps=1)
    o = torch.empty(B, T, H, D, device=qkv.device, dtype=qkv.dtype)
    st = torch.empty(B, H, D, D, device=qkv.device, dtype=torch.float32)
    rec3_kernel[(D // (CI * CO), B * H)](qkv, s, o, st, B, T, NP, H=H, D=D, RO=RO, CO=CO, R2=R2, CI=CI, num_warps=1, num_stages=1)
    return o, st
