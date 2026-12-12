"""Prototype: token-by-token (recurrent) prefill. State tile kept in registers, no matmuls, no scratch state."""
try:
    import torch
except ImportError:          # compile-only use on the laptop
    torch = None
import triton
import triton.language as tl


@triton.jit
def stats_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, s_ptr, B, T, scale,
                 H: tl.constexpr, D: tl.constexpr, NT: tl.constexpr):
    """Per (sequence, token, head): gamma, rk, rq, beta, (k.q) normalised."""
    seq = tl.program_id(0)
    h = tl.program_id(2)
    t = tl.program_id(1) * NT + tl.arange(0, NT)
    m = t < T
    cols = tl.arange(0, D)
    row = qkv_ptr + (seq.to(tl.int64) * T + t[:, None]) * (3 * H * D) + h * D + cols[None, :]
    q = tl.load(row, mask=m[:, None], other=0.0).to(tl.float32)
    k = tl.load(row + H * D, mask=m[:, None], other=0.0).to(tl.float32)
    rq = tl.rsqrt(tl.sum(q * q, axis=1) + 1e-6) * scale
    rk = tl.rsqrt(tl.sum(k * k, axis=1) + 1e-6)
    kq = tl.sum(k * q, axis=1)
    ab = (seq * T + t) * H + h
    x = tl.load(a_ptr + ab, mask=m, other=0.0).to(tl.float32) + tl.load(dtb_ptr + h)
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    gamma = tl.exp(-tl.exp(tl.load(alog_ptr + h)) * sp)
    beta = tl.sigmoid(tl.load(b_ptr + ab, mask=m, other=0.0).to(tl.float32))
    out = s_ptr + ((seq * H + h).to(tl.int64) * T + t) * 8
    tl.store(out + 0, gamma, mask=m)
    tl.store(out + 1, rk, mask=m)
    tl.store(out + 2, rk * beta, mask=m)
    tl.store(out + 3, rq, mask=m)
    tl.store(out + 4, kq * rq, mask=m)


@triton.jit
def rec_kernel(qkv_ptr, s_ptr, o_ptr, state_ptr, B, T,
               H: tl.constexpr, D: tl.constexpr,
               RI: tl.constexpr, CI: tl.constexpr, RO: tl.constexpr, CO: tl.constexpr, LAZY: tl.constexpr):
    # One program: all D key rows x (CI*CO) value columns of one head's state.
    # Tile shape [RI, CI, RO, CO]: Triton hands out threads starting from the LAST dims, so with RO*CO = threads every
    # thread owns an RI x CI patch of the state in registers.
    bh = tl.program_id(1)
    seq = bh // H
    h = bh % H
    rows = (tl.arange(0, RI)[:, None, None, None] + tl.arange(0, RO)[None, None, :, None] * RI)   # [RI,1,RO,1]
    cols = (tl.arange(0, CI)[None, :, None, None] + tl.arange(0, CO)[None, None, None, :] * CI) \
        + tl.program_id(0) * (CI * CO)                                                             # [1,CI,1,CO]
    S = tl.zeros([RI, CI, RO, CO], dtype=tl.float32)
    C: tl.constexpr = 3 * H * D
    base = qkv_ptr + seq.to(tl.int64) * T * C + h * D
    sb = s_ptr + bh.to(tl.int64) * T * 8
    ob = o_ptr + seq.to(tl.int64) * T * (H * D) + h * D
    c = tl.full([], 1.0, tl.float32)
    nq = tl.load(base + rows)
    nk = tl.load(base + H * D + rows)
    nv = tl.load(base + 2 * H * D + cols)
    for t in range(0, T):
        q = nq.to(tl.float32)
        k = nk.to(tl.float32)
        v = nv.to(tl.float32)
        tn = tl.minimum(t + 1, T - 1).to(tl.int64) * C
        nq = tl.load(base + tn + rows)                       # next token's inputs: start loading now
        nk = tl.load(base + tn + H * D + rows)
        nv = tl.load(base + tn + 2 * H * D + cols)
        gamma = tl.load(sb + t * 8 + 0)
        rk = tl.load(sb + t * 8 + 1)
        rkb = tl.load(sb + t * 8 + 2)
        rq = tl.load(sb + t * 8 + 3)
        kqr = tl.load(sb + t * 8 + 4)
        if LAZY:
            c = c * gamma
            if c < 1e-10:
                S = S * c
                c = tl.full([], 1.0, tl.float32)
        else:
            S = S * gamma
        sk = tl.sum(tl.sum(S * k, axis=0, keep_dims=True), axis=2, keep_dims=True)        # [1,CI,1,CO]
        sq = tl.sum(tl.sum(S * q, axis=0, keep_dims=True), axis=2, keep_dims=True)
        d = (v - (c * rk) * sk) * rkb
        S = S + k * (d / c)
        o = (c * rq) * sq + kqr * d
        tl.store(ob + t.to(tl.int64) * (H * D) + cols, o.to(tl.bfloat16))
    tl.store(state_ptr + bh.to(tl.int64) * D * D + rows * D + cols, S * c)


def rec_prefill(qkv, a, b, A_log, dt_bias, RI=16, CI=8, RO=8, CO=4, NT=4, lazy=True, nw=1, **kw):
    B, T, C = qkv.shape
    H = A_log.numel(); D = C // (3 * H)
    s = torch.empty(B * H * T, 8, device=qkv.device, dtype=torch.float32)
    stats_kernel[(B, triton.cdiv(T, NT), H)](qkv, a, b, A_log, dt_bias, s, B, T, D ** -0.5, H=H, D=D, NT=NT, num_warps=1)
    o = torch.empty(B, T, H, D, device=qkv.device, dtype=qkv.dtype)
    st = torch.empty(B, H, D, D, device=qkv.device, dtype=torch.float32)
    rec_kernel[(D // (CI * CO), B * H)](qkv, s, o, st, B, T, H=H, D=D, RI=RI, CI=CI, RO=RO, CO=CO, LAZY=lazy,
                                        num_warps=nw, num_stages=1, **kw)
    return o, st
