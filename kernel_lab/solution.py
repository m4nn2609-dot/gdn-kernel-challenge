"""Submission template. Copy this directory, then replace the bodies below with your own kernels.

Rules of the interface (full contracts in GDN_Kernel_Challenge.pdf, section 3):
  * keep these exact function names and signatures;
  * keep all five functions: the evaluator requires every one of them. Optimize any of them in place; a function you
    leave as the baseline call is still evaluated, but shows no improvement;
  * every input tensor is a contiguous CUDA tensor; don't modify inputs except the state marked "in place";
  * launch your work on torch.cuda.current_stream().

As given, every function just calls the baseline, so `python evaluate.py submission_template` reports ~1.0x.
"""
import torch
import triton
import triton.language as tl

from gdnbench import reference          # the baseline (= the reference); handy while you build your own kernels


# One program = one [BLOCK_T time steps x BLOCK_C channels] tile of one sequence.
# y[t, c] = silu(sum_j w[c, j] * x[t - (K-1) + j, c]); x before t = 0 counts as 0 (the masked loads do the padding).
# The 4 shifted loads overlap almost completely, so taps 1..3 mostly hit the cache: DRAM traffic ~ read x once.
@triton.autotune(
    configs=[triton.Config({"BLOCK_T": bt, "BLOCK_C": bc}, num_warps=w)
             for bt in (16, 32, 64)
             for bc in (64, 128, 256)
             for w in (4, 8)],
    key=["B", "T"],
)
@triton.jit
def conv1d_prefill_kernel(x_ptr, w_ptr, y_ptr, state_ptr, B, T, C,
                          K: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):
    b = tl.program_id(0)
    pt = tl.program_id(1)
    t = pt * BLOCK_T + tl.arange(0, BLOCK_T)                 # [BLOCK_T] my time steps
    c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)   # [BLOCK_C] my channels
    cmask = c < C
    xb = x_ptr + b.to(tl.int64) * T * C                      # start of sequence b (int64: B*T*C can be ~1.6e9)

    acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
    for j in tl.static_range(K):                             # unrolled at compile time: 4 taps
        tt = t - (K - 1) + j                                 # time step that tap j reads
        m = (tt[:, None] >= 0) & (tt[:, None] < T) & cmask[None, :]
        xv = tl.load(xb + tt[:, None] * C + c[None, :], mask=m, other=0.0)   # other=0 IS the zero padding
        wv = tl.load(w_ptr + c * K + j, mask=cmask, other=0.0)               # w[c, j]
        acc += xv.to(tl.float32) * wv.to(tl.float32)[None, :]
    y = acc * tl.sigmoid(acc)                                # silu
    om = (t[:, None] < T) & cmask[None, :]
    tl.store(y_ptr + b.to(tl.int64) * T * C + t[:, None] * C + c[None, :], y.to(y_ptr.dtype.element_ty), mask=om)

    # conv_state[b, c, j] = x[b, T-K+j, c] (0 where T-K+j < 0). Only the first time-block writes it: one writer per channel.
    if pt == 0:
        js = tl.arange(0, K)                                 # (own name: `j` above is the compile-time loop index)
        ts = T - K + js                                      # [K] the last K time steps
        sm = (ts[None, :] >= 0) & cmask[:, None]
        sv = tl.load(xb + ts[None, :] * C + c[:, None], mask=sm, other=0.0)  # [BLOCK_C, K], plain copy (exact)
        tl.store(state_ptr + b * C * K + c[:, None] * K + js[None, :], sv, mask=cmask[:, None])


def conv1d_prefill(x, weight):
    """x [B,T,C] bf16, weight [C,K] bf16 -> (y [B,T,C] bf16, conv_state [B,C,K] bf16)."""
    B, T, C = x.shape
    K = weight.shape[1]
    y = torch.empty_like(x)
    state = torch.empty(B, C, K, device=x.device, dtype=x.dtype)
    grid = lambda meta: (B, triton.cdiv(T, meta["BLOCK_T"]), triton.cdiv(C, meta["BLOCK_C"]))
    conv1d_prefill_kernel[grid](x, weight, y, state, B, T, C, K=K)
    return y, state


# Autotune tries every (BLOCK, num_warps) once per new batch size B and keeps the fastest.
# restore_value: tuning runs the kernel many times, and each run shifts the state in place, so Triton
# saves conv_state before tuning and restores it after every trial run.
@triton.autotune(
    configs=[triton.Config({"BLOCK": blk}, num_warps=w)
             for blk in (64, 128, 256, 512, 1024)
             for w in (1, 2, 4, 8)],
    key=["B"],
    restore_value=["state_ptr"],
)
@triton.jit
def conv1d_decode_kernel(x_ptr,state_ptr,w_ptr,y_ptr,B,C,BLOCK:tl.constexpr,K:tl.constexpr):
    b=tl.program_id(0)
    c=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    j=tl.arange(0,K)
    mask=c[:,None]<C
    st=state_ptr+c[:,None]*K+j[None,:]+b*C*K
    wp=w_ptr+c[:,None]*K+j[None,:]              # weight[c, j]: same layout as the state, minus the batch part
    xp=x_ptr+b*C+c[:,None]+0*j[None,:]
    src=tl.where(j[None,:]<(K-1),st+1,xp)       # slot j <- old slot j+1, last slot <- x
    new=tl.load(src,mask=mask)
    w=tl.load(wp,mask=mask)
    acc=tl.sum(new.to(tl.float32)*w.to(tl.float32),axis=1)   # convert first, then multiply (fp32 math)
    y=acc*tl.sigmoid(acc)
    tl.debug_barrier()                          # every thread finishes reading the old state before anyone overwrites it
    tl.store(st,new,mask=mask)
    tl.store(y_ptr+b*C+c,y.to(y_ptr.dtype.element_ty),mask=c<C)





def conv1d_decode(x, conv_state, weight):
    """x [B,C] bf16, conv_state [B,C,K] bf16 (update in place), weight [C,K] bf16 -> y [B,C] bf16."""
    B,C=x.shape
    K=weight.shape[1]
    y=torch.empty_like(x)
    grid=lambda meta: (B,triton.cdiv(C,meta["BLOCK"]))   # BLOCK comes from autotune
    conv1d_decode_kernel[grid](x,conv_state,weight,y,B,C,K=K)
    return y


# ---------------------------------------------------------------- gdn_prefill (chunked delta rule, chunks of BT=32 tokens)
# Per chunk (same names as reference.delta_rule_chunked):
#   gc = cumsum(g), decay[i,j] = exp(gc_i - gc_j) (j <= i), A = strict_lower((beta k) k^T * decay)
#   Tinv = (I + A)^-1,  w = Tinv (beta k e^gc),  u = Tinv (beta v),  attn = (q k^T) * decay
#   vn = u - w S;  o = (q e^gc) S + attn vn;  S = e^gc_last S + (k e^(gc_last - gc))^T vn
# Three kernels (v3). Each chunk of BT=32 tokens is handled as two halves of HB=16 rows ("blocks").
# Kernel 1 (inv, one program per chunk, all in parallel): row stats (q/k norms, beta, gc), attn, and
#   Tinv = (I + A)^-1 by BLOCKED inversion: the two 16x16 diagonal blocks by forward substitution (15 steps, both
#   at once), the off-diagonal block with two small matmuls:  T21 = -T22 @ A21 @ T11.
#   It only keeps small 16x16 tiles alive (no register spills, short sequential loop).
# Kernel 2 (prep, one program per chunk and BD columns, no loop): w, u, qd, kd from Tinv and the row stats.
# Kernel 3 (scan, one program per (sequence, head, BV value columns)): walks the chunks in order and only does
#   the 4 matmuls that need S. S stays in fp32 registers; the matmul inputs are fp16 (tensor cores).

@triton.jit
def _gdn_gates(a_ptr, b_ptr, seq, h, t0, T, neg_A, dtb, H: tl.constexpr, HB: tl.constexpr):
    """g (log decay) and beta for HB rows starting at token t0. Padded rows (t >= T) get g = 0, beta = 0,
    exactly like the reference's zero padding."""
    t = t0 + tl.arange(0, HB)
    tm = t < T
    ab = (seq * T + t) * H + h
    x = tl.load(a_ptr + ab, mask=tm, other=0.0).to(tl.float32) + dtb
    g = tl.where(tm, neg_A * tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x))), 0.0)
    beta = tl.where(tm, tl.sigmoid(tl.load(b_ptr + ab, mask=tm, other=0.0).to(tl.float32)), 0.0)
    return g, beta


@triton.jit
def _load_half(rowp, col0, cols, tm):
    """One [HB, BDK] slice of raw q or k: fp32 copy (for the norm) and the untouched 16-bit values (for the dots)."""
    x = tl.load(rowp + col0 + cols[None, :], mask=tm[:, None], other=0.0)
    return x.to(tl.float32), x


@triton.jit
def _fwd_subst(A, rr, HB: tl.constexpr):
    """(I + A)^-1 for a strictly lower-triangular HBxHB tile A: row i = e_i - sum_{j<i} A[i,j] * row j."""
    Tm = tl.where(rr[:, None] == rr[None, :], 1.0, 0.0)
    for i in range(1, HB):
        a_i = tl.sum(tl.where(rr[:, None] == i, A, 0.0), axis=0)       # row i of A, indexed by j
        new = tl.sum(a_i[:, None] * Tm, axis=0)                        # sum_j A[i,j] * Tm[j, :]
        Tm = tl.where(rr[:, None] == i, Tm - new[None, :], Tm)
    return Tm


@triton.autotune(configs=[triton.Config({}, num_warps=w, num_stages=1) for w in (1, 2, 4)], key=["B", "T"])
@triton.jit
def gdn_prefill_inv_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr,
                           tinv_ptr, attn_ptr, rq_ptr, rk_ptr, beta_ptr, gc_ptr, cd_ptr,
                           B, T, n_chunks, scale,
                           H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, HB: tl.constexpr,
                           BDK: tl.constexpr):
    c = tl.program_id(0)
    bh = tl.program_id(1)
    seq = bh // H
    h = bh % H
    DT: tl.constexpr = qkv_ptr.dtype.element_ty                  # 16-bit type of the inputs; scratch uses it too
    neg_A = -tl.exp(tl.load(alog_ptr + h))
    dtb = tl.load(dtb_ptr + h)
    g1, b1 = _gdn_gates(a_ptr, b_ptr, seq, h, c * BT, T, neg_A, dtb, H, HB)
    g2, b2 = _gdn_gates(a_ptr, b_ptr, seq, h, c * BT + HB, T, neg_A, dtb, H, HB)
    gc1 = tl.cumsum(g1, axis=0)
    gc2 = tl.cumsum(g2, axis=0) + tl.sum(g1, axis=0)             # cumsum continues across the two halves

    rr = tl.arange(0, HB)
    t1 = c * BT + rr
    t2 = t1 + HB
    tm1 = t1 < T
    tm2 = t2 < T
    rowp1 = qkv_ptr + (seq.to(tl.int64) * T + t1[:, None]) * (3 * H * D)
    rowp2 = qkv_ptr + (seq.to(tl.int64) * T + t2[:, None]) * (3 * H * D)

    # Raw dot products, accumulated over D in slices of BDK columns so no full-width [HB, 128] tile is ever held.
    # l2norm is a per-row scale, so  (q_i/|q_i|).(k_j/|k_j|) = (q_i.k_j) * rq_i * rk_j  -> apply the norms after.
    kk11 = tl.zeros([HB, HB], dtype=tl.float32)
    kk22 = tl.zeros([HB, HB], dtype=tl.float32)
    kk21 = tl.zeros([HB, HB], dtype=tl.float32)
    qk11 = tl.zeros([HB, HB], dtype=tl.float32)
    qk21 = tl.zeros([HB, HB], dtype=tl.float32)
    qk22 = tl.zeros([HB, HB], dtype=tl.float32)
    sq1 = tl.zeros([HB], dtype=tl.float32)
    sq2 = tl.zeros([HB], dtype=tl.float32)
    sk1 = tl.zeros([HB], dtype=tl.float32)
    sk2 = tl.zeros([HB], dtype=tl.float32)
    cols = tl.arange(0, BDK)
    for d0 in tl.static_range(0, D, BDK):
        q1f, q1h = _load_half(rowp1, h * D + d0, cols, tm1)
        q2f, q2h = _load_half(rowp2, h * D + d0, cols, tm2)
        k1f, k1h = _load_half(rowp1, H * D + h * D + d0, cols, tm1)
        k2f, k2h = _load_half(rowp2, H * D + h * D + d0, cols, tm2)
        sq1 += tl.sum(q1f * q1f, axis=1)
        sq2 += tl.sum(q2f * q2f, axis=1)
        sk1 += tl.sum(k1f * k1f, axis=1)
        sk2 += tl.sum(k2f * k2f, axis=1)
        kk11 += tl.dot(k1h, tl.trans(k1h))
        kk22 += tl.dot(k2h, tl.trans(k2h))
        kk21 += tl.dot(k2h, tl.trans(k1h))
        qk11 += tl.dot(q1h, tl.trans(k1h))
        qk21 += tl.dot(q2h, tl.trans(k1h))
        qk22 += tl.dot(q2h, tl.trans(k2h))
    rq1 = tl.rsqrt(sq1 + 1e-6) * scale                           # l2norm(q) / sqrt(D) as a row scale
    rq2 = tl.rsqrt(sq2 + 1e-6) * scale
    rk1 = tl.rsqrt(sk1 + 1e-6)
    rk2 = tl.rsqrt(sk2 + 1e-6)
    low_s = rr[:, None] > rr[None, :]
    low_i = rr[:, None] >= rr[None, :]
    d11 = tl.exp(tl.where(low_i, gc1[:, None] - gc1[None, :], float("-inf")))   # decay inside block 1
    d22 = tl.exp(tl.where(low_i, gc2[:, None] - gc2[None, :], float("-inf")))   # decay inside block 2
    d21 = tl.exp(gc2[:, None] - gc1[None, :])                    # block 2 rows vs block 1 cols: always causal

    base = (bh.to(tl.int64) * n_chunks + c) * BT
    r1 = base + rr                                               # scratch row ids of the two halves
    r2 = base + HB + rr

    # attn = (q k^T) * decay, lower incl. diagonal; block (1,2) is zero
    a11 = qk11 * rq1[:, None] * rk1[None, :] * d11
    a21 = qk21 * rq2[:, None] * rk1[None, :] * d21
    a22 = qk22 * rq2[:, None] * rk2[None, :] * d22
    tl.store(attn_ptr + r1[:, None] * BT + rr[None, :], a11.to(DT))
    tl.store(attn_ptr + r1[:, None] * BT + HB + rr[None, :], tl.zeros([HB, HB], dtype=DT))
    tl.store(attn_ptr + r2[:, None] * BT + rr[None, :], a21.to(DT))
    tl.store(attn_ptr + r2[:, None] * BT + HB + rr[None, :], a22.to(DT))

    # A = strict_lower((beta k) k^T * decay), in blocks
    A11 = tl.where(low_s, kk11 * rk1[:, None] * rk1[None, :] * b1[:, None] * d11, 0.0)
    A22 = tl.where(low_s, kk22 * rk2[:, None] * rk2[None, :] * b2[:, None] * d22, 0.0)
    A21 = kk21 * rk2[:, None] * rk1[None, :] * b2[:, None] * d21

    # blocked inverse: [[A11, 0], [A21, A22]]^-1 = [[T11, 0], [-T22 A21 T11, T22]]
    T11 = _fwd_subst(A11, rr, HB)
    T22 = _fwd_subst(A22, rr, HB)
    T21 = -tl.dot(tl.dot(T22, A21, input_precision="ieee"), T11, input_precision="ieee")
    tl.store(tinv_ptr + r1[:, None] * BT + rr[None, :], T11)
    tl.store(tinv_ptr + r1[:, None] * BT + HB + rr[None, :], tl.zeros([HB, HB], dtype=tl.float32))
    tl.store(tinv_ptr + r2[:, None] * BT + rr[None, :], T21)
    tl.store(tinv_ptr + r2[:, None] * BT + HB + rr[None, :], T22)

    # per-row stats for the prep kernel
    tl.store(rq_ptr + r1, rq1)
    tl.store(rq_ptr + r2, rq2)
    tl.store(rk_ptr + r1, rk1)
    tl.store(rk_ptr + r2, rk2)
    tl.store(beta_ptr + r1, b1)
    tl.store(beta_ptr + r2, b2)
    tl.store(gc_ptr + r1, gc1)
    tl.store(gc_ptr + r2, gc2)
    tl.store(cd_ptr + bh.to(tl.int64) * n_chunks + c, tl.exp(tl.sum(g1, axis=0) + tl.sum(g2, axis=0)))


@triton.autotune(
    configs=[triton.Config({"BD": bd}, num_warps=w, num_stages=1) for bd in (32, 64) for w in (2, 4)],
    key=["B", "T"],
)
@triton.jit
def gdn_prefill_prep_kernel(qkv_ptr, tinv_ptr, rq_ptr, rk_ptr, beta_ptr, gc_ptr,
                            w_ptr, u_ptr, qd_ptr, kd_ptr, B, T, n_chunks,
                            H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
    c = tl.program_id(0)
    bh = tl.program_id(1)
    seq = bh // H
    h = bh % H
    rr = tl.arange(0, BT)
    DT: tl.constexpr = qkv_ptr.dtype.element_ty
    cols = tl.program_id(2) * BD + tl.arange(0, BD)              # my BD of the 128 columns
    t = c * BT + rr
    tm = t < T
    base = (bh.to(tl.int64) * n_chunks + c) * BT
    rows = base + rr
    rq = tl.load(rq_ptr + rows)
    rk = tl.load(rk_ptr + rows)
    beta = tl.load(beta_ptr + rows)
    gc = tl.load(gc_ptr + rows)
    Tm = tl.load(tinv_ptr + rows[:, None] * BT + rr[None, :])    # [BT, BT] fp32

    rowp = qkv_ptr + (seq.to(tl.int64) * T + t[:, None]) * (3 * H * D)
    q = tl.load(rowp + h * D + cols[None, :], mask=tm[:, None], other=0.0).to(tl.float32) * rq[:, None]
    k = tl.load(rowp + H * D + h * D + cols[None, :], mask=tm[:, None], other=0.0).to(tl.float32) * rk[:, None]
    v = tl.load(rowp + 2 * H * D + h * D + cols[None, :], mask=tm[:, None], other=0.0).to(tl.float32)

    egc = tl.exp(gc)
    gl = tl.sum(tl.where(rr == BT - 1, gc, 0.0), axis=0)           # gc of the chunk's last row
    w = tl.dot(Tm, k * (beta * egc)[:, None], input_precision="ieee")   # [BT, BD]
    u = tl.dot(Tm, v * beta[:, None], input_precision="ieee")           # [BT, BD]

    rd = rows[:, None] * D + cols[None, :]
    tl.store(w_ptr + rd, w.to(DT))
    tl.store(u_ptr + rd, u)
    tl.store(qd_ptr + rd, (q * egc[:, None]).to(DT))
    tl.store(kd_ptr + rd, (k * tl.exp(gl - gc)[:, None]).to(DT))


@triton.autotune(
    configs=[triton.Config({"BV": bv}, num_warps=w, num_stages=s)
             for bv in (16, 32, 64) for w in (2, 4, 8) for s in (1, 2)],
    key=["B", "T"],
)
@triton.jit
def gdn_prefill_scan_kernel(w_ptr, u_ptr, qd_ptr, kd_ptr, attn_ptr, cd_ptr, o_ptr, state_ptr,
                            B, T, n_chunks,
                            H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr):
    # The state is kept as two halves of D/2 key rows (S1 = rows 0..63, S2 = rows 64..127) and w/qd/kd are loaded
    # in matching halves: every matmul then works on [BT, 64] tiles instead of [BT, 128] (far fewer spills).
    bh = tl.program_id(0)
    seq = bh // H
    h = bh % H
    D2: tl.constexpr = D // 2
    DT: tl.constexpr = w_ptr.dtype.element_ty
    kk = tl.arange(0, D2)
    rr = tl.arange(0, BT)
    vv = tl.program_id(1) * BV + tl.arange(0, BV)
    S1 = tl.zeros([D2, BV], dtype=tl.float32)
    S2 = tl.zeros([D2, BV], dtype=tl.float32)
    for c in range(0, n_chunks):
        base = (bh.to(tl.int64) * n_chunks + c) * BT
        rd = (base + rr[:, None]) * D
        u = tl.load(u_ptr + rd + vv[None, :])                          # [BT, BV] fp32
        attn = tl.load(attn_ptr + (base + rr[:, None]) * BT + rr[None, :])   # [BT, BT]
        cd = tl.load(cd_ptr + bh.to(tl.int64) * n_chunks + c)
        S1h = S1.to(DT)                                        # matmul inputs only; S stays fp32
        S2h = S2.to(DT)
        # vn = u - w S   (new values the state doesn't predict)
        vn = u - tl.dot(tl.load(w_ptr + rd + kk[None, :]), S1h) - tl.dot(tl.load(w_ptr + rd + D2 + kk[None, :]), S2h)
        vn16 = vn.to(DT)
        # o = qd S + attn vn
        o = (tl.dot(tl.load(qd_ptr + rd + kk[None, :]), S1h) + tl.dot(tl.load(qd_ptr + rd + D2 + kk[None, :]), S2h)
             + tl.dot(attn, vn16))
        # S = cd S + kd^T vn
        S1 = S1 * cd + tl.dot(tl.trans(tl.load(kd_ptr + rd + kk[None, :])), vn16)
        S2 = S2 * cd + tl.dot(tl.trans(tl.load(kd_ptr + rd + D2 + kk[None, :])), vn16)
        t = c * BT + rr
        optr = o_ptr + ((seq.to(tl.int64) * T + t[:, None]) * H + h) * D + vv[None, :]
        tl.store(optr, o.to(o_ptr.dtype.element_ty), mask=(t < T)[:, None])
    sbase = state_ptr + (bh.to(tl.int64) * D + kk[:, None]) * D + vv[None, :]
    tl.store(sbase, S1)
    tl.store(sbase + D2 * D, S2)


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    B, T, C = qkv.shape
    H = A_log.numel()
    D = C // (3 * H)
    BT = 32     # chunk size: the chunked form is exact for any size; 32 keeps every tile within the T4's 64 KB smem
    n_chunks = triton.cdiv(T, BT)
    scale = D ** -0.5
    dev = qkv.device
    rows = B * H * n_chunks * BT
    w = torch.empty(rows, D, device=dev, dtype=qkv.dtype)          # scratch, per chunk
    u = torch.empty(rows, D, device=dev, dtype=torch.float32)
    qd = torch.empty(rows, D, device=dev, dtype=qkv.dtype)
    kd = torch.empty(rows, D, device=dev, dtype=qkv.dtype)
    attn = torch.empty(rows, BT, device=dev, dtype=qkv.dtype)
    tinv = torch.empty(rows, BT, device=dev, dtype=torch.float32)
    rq, rk, beta, gc = (torch.empty(rows, device=dev, dtype=torch.float32) for _ in range(4))
    cd = torch.empty(B * H * n_chunks, device=dev, dtype=torch.float32)
    gdn_prefill_inv_kernel[(n_chunks, B * H)](qkv, a, b, A_log, dt_bias, tinv, attn, rq, rk, beta, gc, cd,
                                              B, T, n_chunks, scale, H=H, D=D, BT=BT, HB=BT // 2, BDK=32)
    prep_grid = lambda meta: (n_chunks, B * H, triton.cdiv(D, meta["BD"]))
    gdn_prefill_prep_kernel[prep_grid](qkv, tinv, rq, rk, beta, gc, w, u, qd, kd, B, T, n_chunks,
                                       H=H, D=D, BT=BT)
    o = torch.empty(B, T, H, D, device=dev, dtype=qkv.dtype)
    state = torch.empty(B, H, D, D, device=dev, dtype=torch.float32)
    grid = lambda meta: (B * H, triton.cdiv(D, meta["BV"]))
    gdn_prefill_scan_kernel[grid](w, u, qd, kd, attn, cd, o, state, B, T, n_chunks, H=H, D=D, BT=BT)
    return o, state


# One program = one (sequence, head) pair and BV columns (value dims) of its 128x128 fp32 state S[k, v].
# Every column of S is independent in one decode step (kv[v], delta[v], S[:, v] and o[v] only touch column v),
# so we split the state by columns: each program reads its [128, BV] slice once, updates it in registers,
# writes it back once. The state (64 KB per head) is ~all of the memory traffic.
@triton.autotune(
    configs=[triton.Config({"BV": bv}, num_warps=w)
             for bv in (8, 16, 32, 64)
             for w in (1, 2, 4, 8)],              # 1 warp + BV=8 = FLA's fused_recurrent choice
    key=["B"],
    restore_value=["state_ptr"],          # in-place state: undo the autotune trial runs
)
@triton.jit
def gdn_decode_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, state_ptr, o_ptr, B, scale,
                      H: tl.constexpr, D: tl.constexpr, BV: tl.constexpr):
    bh = tl.program_id(0)                                    # = seq * H + head
    seq = bh // H
    h = bh % H
    kk = tl.arange(0, D)                                     # [D]  key dims (rows of S)
    vv = tl.program_id(1) * BV + tl.arange(0, BV)            # [BV] my value dims (columns of S)

    # q, k, v of this head: q = channels [h*D, h*D+D), k = +H*D, v = +2*H*D
    row = qkv_ptr + seq * 3 * H * D
    q = tl.load(row + h * D + kk).to(tl.float32)
    k = tl.load(row + H * D + h * D + kk).to(tl.float32)
    v = tl.load(row + 2 * H * D + h * D + vv).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * scale   # l2norm(q) / sqrt(D)
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)           # l2norm(k)

    # per-head scalars: decay g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)
    x = tl.load(a_ptr + bh).to(tl.float32) + tl.load(dtb_ptr + h)
    softplus = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))     # same threshold as torch's softplus
    g = -tl.exp(tl.load(alog_ptr + h)) * softplus
    beta = tl.sigmoid(tl.load(b_ptr + bh).to(tl.float32))

    # the recurrence on my [D, BV] slice, all fp32 in registers
    sp = state_ptr + bh.to(tl.int64) * D * D + kk[:, None] * D + vv[None, :]   # columns contiguous -> coalesced
    S = tl.load(sp) * tl.exp(g)                              # 1. decay
    # v6: both reductions read the SAME decayed S, so they can run side by side (no second dependent pass):
    #   o = (S + k delta^T)^T q = S^T q + (k.q) delta
    kv = tl.sum(S * k[:, None], axis=0)                      # [BV]  (S^T k)[v]
    sq = tl.sum(S * q[:, None], axis=0)                      # [BV]  (S^T q)[v]
    delta = (v - kv) * beta
    o = sq + tl.sum(k * q, axis=0) * delta                   # 3. o = S_new^T q without re-reading S_new
    S = S + k[:, None] * delta[None, :]                      # 2. delta-rule update (rank-1)
    tl.debug_barrier()                                       # all reads of the old state done before writing
    tl.store(sp, S)
    tl.store(o_ptr + bh * D + vv, o.to(o_ptr.dtype.element_ty))


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """qkv [B,C] bf16, a/b [B,H] bf16, A_log/dt_bias [H] fp32, state [B,H,D,D] fp32 (update in place) -> o [B,H,D] bf16."""
    B = qkv.shape[0]
    H = A_log.numel()
    D = qkv.shape[1] // (3 * H)
    o = torch.empty(B, H, D, device=qkv.device, dtype=qkv.dtype)
    grid = lambda meta: (B * H, triton.cdiv(D, meta["BV"]))
    gdn_decode_kernel[grid](qkv, a, b, A_log, dt_bias, state, o, B, D ** -0.5, H=H, D=D)
    return o

# Autotune: Triton tries each config below the first time it sees a new N, times them, and keeps the fastest.
# ROWS = rows per program, num_warps = groups of 32 threads per program.
@triton.autotune(
    configs=[triton.Config({"ROWS": r}, num_warps=w)
             for r in (1, 2, 4, 8, 16, 32)
             for w in (1, 2, 4, 8)],
    key=["N"],
)
@triton.jit
def my_kernel(x_ptr,z_ptr,y_ptr,w_ptr,eps,N,D:tl.constexpr,ROWS:tl.constexpr):
    pid=tl.program_id(0)                        # one program = one tile of ROWS rows
    rows=pid*ROWS+tl.arange(0,ROWS)             # [ROWS]  which rows this program owns
    cols=tl.arange(0,D)                         # [D]     0..127
    offs=rows[:,None]*D+cols[None,:]            # [ROWS, D] memory position of every element
    mask=rows[:,None]<N                         # [ROWS, 1] last tile may run past row N-1
    x=tl.load(x_ptr+offs,mask=mask,other=0.0).to(tl.float32)
    z=tl.load(z_ptr+offs,mask=mask,other=0.0).to(tl.float32)
    w=tl.load(w_ptr+cols)                       # [D] same weight for every row
    x_sq=x*x                                    # keep x untouched, we need it below
    mean_sq=tl.sum(x_sq,axis=1)/D               # [ROWS] one mean per row (sum across columns)
    r=tl.rsqrt(mean_sq+eps)                     # [ROWS]
    silu_z=z*tl.sigmoid(z)
    y=w[None,:]*x*r[:,None]*silu_z              # broadcast: w per column, r per row
    tl.store(y_ptr+offs,y.to(y_ptr.dtype.element_ty),mask=mask)


def gated_rmsnorm(x, z, weight, eps):
    """x/z [N,D] bf16, weight [D] fp32, eps float -> y [N,D] bf16."""
    y=torch.empty_like(x)
    N,D=x.shape
    grid=lambda meta: (triton.cdiv(N,meta["ROWS"]),)   # grid depends on the ROWS autotune picks
    my_kernel[grid](x,z,y,weight,eps,N,D=D)
    return y


# ---------------------------------------------------------------------------------------------------------------
# Part 2 (optional): your own backbone for the end-to-end evaluation (contract: GDN_Kernel_Challenge.pdf, section 4).
# Without a class named `Backbone`, the end-to-end part runs the organizers' pipeline with the five kernels above.
# This version is exactly that, written out, so you can see the interface; replace it with your optimized model.
from gdnbench.backbone import SlotBackbone                                     # noqa: E402
from gdnbench.slots import Slots                                               # noqa: E402


class Backbone(SlotBackbone):
    def __init__(self, weights, dims):
        # weights: your private copy of the bf16 weights ({name: CUDA tensor}); re-layout or quantize them here if you like
        my_kernels = Slots(conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm)
        super().__init__(weights, dims, my_kernels)

    # prefill(input_ids [B, T], max_len) -> logits [B, vocab]   and   decode(input_ids [B]) -> logits [B, vocab]
    # are inherited from SlotBackbone; override them in your own backbone.
