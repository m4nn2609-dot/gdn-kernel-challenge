"""Part 1: the five kernels, written in Triton.

Each function has the name and signature the evaluator expects (GDN_Kernel_Challenge.pdf, section 3), allocates its
outputs, and launches one or more Triton kernels on the current CUDA stream. Inputs are never modified, except the
state tensors that the spec marks "update in place". Sums and the recurrent state are kept in fp32; matmul inputs
in the chunked gdn_prefill are 16-bit (tensor cores need that), and outputs are rounded to the input dtype.

Credits: the chunked form of the delta rule is from the Gated DeltaNet / DeltaNet papers (Yang et al.). Several kernel
ideas follow flash-linear-attention ("FLA", MIT licence, https://github.com/fla-org/flash-linear-attention); each place
that uses one says so.
"""
import torch
import triton
import triton.language as tl


# Autotuning: a kernel's best block size depends roughly on how much work there is, not on the exact size. Triton times
# every config in the list once per distinct "key" and remembers the fastest. With the exact B and T as key, each new
# input size would be tuned again; so we pass a coarse size bucket and use that as the key instead.
# Any config gives correct results for any size: the bucket only decides which one is used.
# do_not_specialize: compile one version for all values of these integers (by default Triton also compiles separate
# versions for "equals 1" and "multiple of 16", which would mean more compiling on the first call of some sizes).
def _rows(x):
    """Distance in elements between consecutive rows of x ([B, C] or [B, T, C], columns contiguous), or None if the
    rows are not evenly spaced. The backbone passes column slices of one wide matmul output (q|k|v|z|b|a): there rows
    are further apart than C, and the kernels read them in place instead of copying them out first."""
    if x.stride(-1) != 1:
        return None
    if x.dim() == 2:
        return x.stride(0) if x.shape[0] > 1 else x.shape[1]
    B, T, C = x.shape
    if T == 1:
        return x.stride(0) if B > 1 else C
    if B > 1 and x.stride(0) != T * x.stride(1):
        return None
    return x.stride(1)


def _bucket(n):
    """ceil(log4(n)): 1 -> 0, 2..4 -> 1, 5..16 -> 2, 17..64 -> 3, 65..256 -> 4, ..."""
    return ((n - 1).bit_length() + 1) // 2


# One program = one [BLOCK_T time steps x BLOCK_C channels] tile of one sequence.
# y[t, c] = silu(sum_j w[c, j] * x[t - (K-1) + j, c]); x before t = 0 counts as 0 (the masked loads do the padding).
# The 4 shifted loads overlap almost completely, so taps 1..3 mostly hit the cache: DRAM traffic ~ read x once.
@triton.autotune(
    configs=[triton.Config({"BLOCK_T": bt, "BLOCK_C": bc}, num_warps=w)
             for bt, bc, w in ((16, 64, 4), (16, 128, 4), (16, 256, 8), (32, 64, 4), (32, 128, 4), (32, 256, 8))],
    key=["size_bucket"],
)
@triton.jit(do_not_specialize=["T", "SX", "size_bucket"])
def conv1d_prefill_kernel(x_ptr, w_ptr, y_ptr, state_ptr, T, SX, size_bucket,
                          C: tl.constexpr, K: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):
    b = tl.program_id(0)
    pt = tl.program_id(1)
    t0 = pt * BLOCK_T                                        # my first time step
    r = tl.arange(0, BLOCK_T)                                # [BLOCK_T] row inside my tile
    t = t0 + r                                               # [BLOCK_T] my time steps
    c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)   # [BLOCK_C] my channels
    cmask = c < C
    xb = x_ptr + b.to(tl.int64) * T * SX                     # start of sequence b (int64: these offsets can pass 2^31)
    xtile = r[:, None] * SX + c[None, :]                     # x rows are SX elements apart (SX = C if x is contiguous)
    tile = r[:, None] * C + c[None, :]                       # y is contiguous. Offsets inside a tile: int32 is enough

    acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
    for j in tl.static_range(K):                             # unrolled at compile time: 4 taps
        back = K - 1 - j                                     # tap j reads `back` steps into the past
        tt = t - back
        m = (tt[:, None] >= 0) & (tt[:, None] < T) & cmask[None, :]
        xv = tl.load(xb + (t0 - back).to(tl.int64) * SX + xtile, mask=m, other=0.0)  # other=0 IS the zero padding
        wv = tl.load(w_ptr + c * K + j, mask=cmask, other=0.0)               # w[c, j]
        acc += xv.to(tl.float32) * wv.to(tl.float32)[None, :]
    y = acc * tl.sigmoid(acc)                                # silu
    om = (t[:, None] < T) & cmask[None, :]
    tl.store(y_ptr + (b.to(tl.int64) * T + t0) * C + tile, y.to(y_ptr.dtype.element_ty), mask=om)

    # conv_state[b, c, j] = x[b, T-K+j, c] (0 where T-K+j < 0). Only the first time-block writes it: one writer per channel.
    if pt == 0:
        js = tl.arange(0, K)                                 # (own name: `j` above is the compile-time loop index)
        ts = T - K + js                                      # [K] the last K time steps
        sm = (ts[None, :] >= 0) & cmask[:, None]
        sv = tl.load(xb + ts[None, :].to(tl.int64) * SX + c[:, None], mask=sm, other=0.0)  # [BLOCK_C, K], plain copy (exact)
        tl.store(state_ptr + b.to(tl.int64) * C * K + c[:, None] * K + js[None, :], sv, mask=cmask[:, None])


def conv1d_prefill(x, weight, state=None):
    """x [B,T,C] bf16, weight [C,K] bf16 -> (y [B,T,C] bf16, conv_state [B,C,K] bf16).
    Backbone extras: x may be a column slice of a wider tensor; `state` = where to write conv_state (any 16-bit type)."""
    B, T, C = x.shape
    K = weight.shape[1]
    SX = _rows(x)
    if SX is None:
        x = x.contiguous()
        SX = C
    y = torch.empty(B, T, C, device=x.device, dtype=x.dtype)
    if state is None:
        state = torch.empty(B, C, K, device=x.device, dtype=x.dtype)
    grid = lambda meta: (B, triton.cdiv(T, meta["BLOCK_T"]), triton.cdiv(C, meta["BLOCK_C"]))
    conv1d_prefill_kernel[grid](x, weight, y, state, T, SX, _bucket(B * T), C=C, K=K)
    return y, state


# One program = BLOCK channels of one sequence. The shifted window and the new input are read once, used for the output,
# and written back as the new state.
# restore_value: tuning runs the kernel many times, and each run shifts the state in place, so Triton
# saves conv_state before tuning and restores it after every trial run.
@triton.autotune(
    configs=[triton.Config({"BLOCK": blk}, num_warps=w)
             for blk, w in ((64, 1), (256, 2), (256, 8), (512, 4), (1024, 4), (1024, 8))],
    key=["size_bucket"],
    restore_value=["state_ptr"],
)
@triton.jit(do_not_specialize=["SX", "size_bucket"])
def conv1d_decode_kernel(x_ptr,state_ptr,w_ptr,y_ptr,SX,size_bucket,C:tl.constexpr,BLOCK:tl.constexpr,K:tl.constexpr):
    b=tl.program_id(0).to(tl.int64)
    c=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    j=tl.arange(0,K)
    mask=c[:,None]<C
    st=state_ptr+c[:,None]*K+j[None,:]+b*C*K
    wp=w_ptr+c[:,None]*K+j[None,:]              # weight[c, j]: same layout as the state, minus the batch part
    xp=x_ptr+b*SX+c[:,None]+0*j[None,:]          # x rows are SX apart (SX = C if x is contiguous)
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
    SX=_rows(x)
    if SX is None:
        x=x.contiguous()
        SX=C
    y=torch.empty(B,C,device=x.device,dtype=x.dtype)
    grid=lambda meta: (B,triton.cdiv(C,meta["BLOCK"]))   # BLOCK comes from autotune
    conv1d_decode_kernel[grid](x,conv_state,weight,y,SX,_bucket(B),C=C,K=K)
    return y


# ================================================================ gdn_prefill: two algorithms with the same result
# 1. Chunked: handles 32 tokens at once. It does more arithmetic in total, but almost all of it is matmuls, which GPUs
#    with tensor cores (matmul hardware that Triton can use: Ampere = sm_80 and newer) run very fast.
# 2. Token by token: the plain recurrence. It does the least arithmetic, and needs no matmuls. On GPUs where Triton has
#    no tensor cores (e.g. T4 = sm_75) the matmuls of (1) are ordinary multiply-adds, so doing less work wins.
# gdn_prefill() at the end of this part picks one by the GPU's architecture.

# ---------------------------------------------------------------- 1. chunked delta rule, chunks of BT=32 tokens
# Per chunk (same names as reference.delta_rule_chunked):
#   gc = cumsum(g), decay[i,j] = exp(gc_i - gc_j) (j <= i), A = strict_lower((beta k) k^T * decay)
#   Tinv = (I + A)^-1,  w = Tinv (beta k e^gc),  u = Tinv (beta v),  attn = (q k^T) * decay
#   vn = u - w S;  o = (q e^gc) S + attn vn;  S = e^gc_last S + (k e^(gc_last - gc))^T vn
# Three kernels; each chunk of BT=32 tokens is handled as two halves of HB=16 rows:
# Kernel 1 (inv, one program per chunk, all in parallel): row stats (q/k norms, beta, gc), attn, and Tinv = (I + A)^-1
#   by BLOCKED inversion: the two 16x16 diagonal blocks by forward substitution, the off-diagonal block with two small
#   matmuls, T21 = -T22 A21 T11. Only 16x16 tiles are alive, so they fit in registers, and the sequential loop is short.
#   (Standard formula for a block-triangular inverse; FLA inverts its chunks with the same blocking.)
# Kernel 2 (prep, one program per chunk and BD columns, no loop): w and u from Tinv and the row stats.
# Kernel 3 (scan, one program per (sequence, head, BV value columns)): walks the chunks in order and only does the
#   matmuls that need S. S stays in fp32 registers. It reads the raw q and k and scales them itself (qd = q e^gc,
#   kd = k e^(gc_last - gc), with the norms), so these never make a round trip through memory.
#   (Same split as FLA's chunk_delta_h: one kernel that loops over chunks and owns a slice of the state's columns,
#   because the columns never interact.)
# Program ids are ordered so that programs reading the same data (the column blocks of one chunk in prep, of one
# (sequence, head) in scan) are neighbours: they run at the same time and the second one finds the data in L2.
# Scratch buffers (w, u, attn) use the INPUT's 16-bit type. bf16 inputs can be as large as 1e38, fp16 stops at 65504:
# storing bf16 data in fp16 would overflow to inf for large (but valid) inputs. Tinv and the row stats stay fp32.
# The matmuls take 16-bit inputs because that is what tensor cores (matmul hardware) need; the sums are done in fp32.

@triton.jit
def _gdn_gates(a_ptr, b_ptr, seq, h, t0, T, SA, neg_A, dtb, H: tl.constexpr, HB: tl.constexpr):
    """g (log decay) and beta for HB rows starting at token t0. Padded rows (t >= T) get g = 0, beta = 0,
    exactly like the reference's zero padding. Rows of a and b are SA elements apart (SA = H if contiguous)."""
    t = t0 + tl.arange(0, HB)
    tm = t < T
    ab = (seq.to(tl.int64) * T + t) * SA + h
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


@triton.autotune(configs=[triton.Config({}, num_warps=w, num_stages=1) for w in (1, 2, 4)], key=["size_bucket"])
@triton.jit(do_not_specialize=["T", "SA", "n_chunks", "size_bucket"])
def gdn_prefill_inv_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr,
                           tinv_ptr, attn_ptr, rq_ptr, rk_ptr, beta_ptr, gc_ptr, cd_ptr,
                           T, SA, n_chunks, size_bucket, scale,
                           H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, HB: tl.constexpr,
                           BDK: tl.constexpr):
    c = tl.program_id(0)
    bh = tl.program_id(1)
    seq = bh // H
    h = bh % H
    DT: tl.constexpr = qkv_ptr.dtype.element_ty                  # 16-bit type of the inputs; scratch uses it too
    neg_A = -tl.exp(tl.load(alog_ptr + h))
    dtb = tl.load(dtb_ptr + h)
    g1, b1 = _gdn_gates(a_ptr, b_ptr, seq, h, c * BT, T, SA, neg_A, dtb, H, HB)
    g2, b2 = _gdn_gates(a_ptr, b_ptr, seq, h, c * BT + HB, T, SA, neg_A, dtb, H, HB)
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
    configs=[triton.Config({"BD": bd}, num_warps=w, num_stages=1) for bd, w in ((32, 2), (32, 4), (64, 4))],
    key=["size_bucket"],
)
@triton.jit(do_not_specialize=["T", "n_chunks", "size_bucket"])
def gdn_prefill_prep_kernel(qkv_ptr, tinv_ptr, rk_ptr, beta_ptr, gc_ptr,
                            w_ptr, u_ptr, T, n_chunks, size_bucket,
                            H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
    # neighbouring program ids = the column blocks of one chunk: they share the chunk's rows and Tinv via L2
    ND: tl.constexpr = D // BD
    pid = tl.program_id(0)
    c = (pid // ND) % n_chunks
    bh = pid // (ND * n_chunks)
    seq = bh // H
    h = bh % H
    rr = tl.arange(0, BT)
    DT: tl.constexpr = qkv_ptr.dtype.element_ty
    cols = (pid % ND) * BD + tl.arange(0, BD)                    # my BD of the 128 columns
    t = c * BT + rr
    tm = t < T
    base = (bh.to(tl.int64) * n_chunks + c) * BT
    rows = base + rr
    rk = tl.load(rk_ptr + rows)
    beta = tl.load(beta_ptr + rows)
    gc = tl.load(gc_ptr + rows)
    Tm = tl.load(tinv_ptr + rows[:, None] * BT + rr[None, :])    # [BT, BT] fp32

    rowp = qkv_ptr + (seq.to(tl.int64) * T + t[:, None]) * (3 * H * D)
    k = tl.load(rowp + H * D + h * D + cols[None, :], mask=tm[:, None], other=0.0).to(tl.float32) * rk[:, None]
    v = tl.load(rowp + 2 * H * D + h * D + cols[None, :], mask=tm[:, None], other=0.0).to(tl.float32)

    egc = tl.exp(gc)
    w = tl.dot(Tm, k * (beta * egc)[:, None], input_precision="ieee")   # [BT, BD]
    u = tl.dot(Tm, v * beta[:, None], input_precision="ieee")           # [BT, BD]

    rd = rows[:, None] * D + cols[None, :]
    tl.store(w_ptr + rd, w.to(DT))
    tl.store(u_ptr + rd, u.to(DT))


@triton.autotune(
    # num_stages=2: Triton loads the next chunk's tiles while the current chunk is computed (Ampere and newer copy
    # memory to shared memory in the background); with one long sequence the loop's waiting on memory is most of the time
    configs=[triton.Config({"BV": bv}, num_warps=w, num_stages=st)
             for bv, w, st in ((16, 4, 1), (16, 8, 1), (32, 2, 1), (32, 4, 1), (32, 8, 1), (64, 4, 1),
                               (16, 4, 2), (32, 4, 2), (16, 8, 2))],
    key=["batch_bucket", "len_bucket", "FUSED"],  # B decides how many programs run at once, T how long each one is
)
@triton.jit(do_not_specialize=["T", "n_chunks", "batch_bucket", "len_bucket"])
def gdn_prefill_scan_kernel(qkv_ptr, rq_ptr, rk_ptr, gc_ptr, beta_ptr, tinv_ptr, w_ptr, u_ptr, attn_ptr, cd_ptr, o_ptr,
                            state_ptr, T, n_chunks, batch_bucket, len_bucket,
                            H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
                            FUSED: tl.constexpr):
    # The state is kept as two halves of D/2 key rows (S1 = rows 0..63, S2 = rows 64..127) and w, q, k are loaded
    # in matching halves: every matmul then works on [BT, 64] tiles instead of [BT, 128] (far fewer spills).
    # The NV programs of one (sequence, head) read the same w, q, k: give them neighbouring program ids, so they run
    # at the same time and the second reader finds the data in the L2 cache.
    # FUSED: w = Tinv (beta k e^gc) and u = Tinv (beta v) are made here from Tinv and the k, v this loop loads anyway,
    # instead of being written by the prep kernel and read back: with many sequences at once the scan waits on memory,
    # and this removes the prep kernel's reads and writes and the scan's reads of w and u. (With few sequences the
    # loop's own length decides, so the extra matmuls there would cost time: the caller picks.)
    NV: tl.constexpr = D // BV
    pid = tl.program_id(0)
    bh = pid // NV
    seq = bh // H
    h = bh % H
    D2: tl.constexpr = D // 2
    DT: tl.constexpr = qkv_ptr.dtype.element_ty
    kk = tl.arange(0, D2)
    rr = tl.arange(0, BT)
    vv = (pid % NV) * BV + tl.arange(0, BV)
    S1 = tl.zeros([D2, BV], dtype=tl.float32)
    S2 = tl.zeros([D2, BV], dtype=tl.float32)
    for c in range(0, n_chunks):
        base = (bh.to(tl.int64) * n_chunks + c) * BT
        rd = (base + rr[:, None]) * D
        attn = tl.load(attn_ptr + (base + rr[:, None]) * BT + rr[None, :])   # [BT, BT]
        cd = tl.load(cd_ptr + bh.to(tl.int64) * n_chunks + c)
        # qd = l2norm(q)/sqrt(D) * e^gc and kd = l2norm(k) * e^(gc_last - gc), made here from the raw q and k:
        # the same numbers prep used to write to memory, without the round trip
        gc = tl.load(gc_ptr + base + rr)
        sq = tl.load(rq_ptr + base + rr) * tl.exp(gc)
        sk = tl.load(rk_ptr + base + rr) * tl.exp(tl.load(gc_ptr + base + BT - 1) - gc)
        t = c * BT + rr
        tm = (t < T)[:, None]
        rowp = qkv_ptr + (seq.to(tl.int64) * T + t[:, None]) * (3 * H * D) + h * D + kk[None, :]
        S1h = S1.to(DT)                                        # matmul inputs only; S stays fp32
        S2h = S2.to(DT)
        k1r = tl.load(rowp + H * D, mask=tm, other=0.0).to(tl.float32)        # raw k, two halves of D/2 columns
        k2r = tl.load(rowp + H * D + D2, mask=tm, other=0.0).to(tl.float32)
        if FUSED:
            Tm = tl.load(tinv_ptr + (base + rr[:, None]) * BT + rr[None, :])  # [BT, BT] fp32
            beta = tl.load(beta_ptr + base + rr)
            sw = tl.load(rk_ptr + base + rr) * beta * tl.exp(gc)             # l2norm(k) * beta * e^gc, per row
            w1 = tl.dot(Tm, k1r * sw[:, None], input_precision="tf32").to(DT)
            w2 = tl.dot(Tm, k2r * sw[:, None], input_precision="tf32").to(DT)
            vp = qkv_ptr + (seq.to(tl.int64) * T + t[:, None]) * (3 * H * D) + 2 * H * D + h * D + vv[None, :]
            v = tl.load(vp, mask=tm, other=0.0).to(tl.float32)
            u = tl.dot(Tm, v * beta[:, None], input_precision="tf32").to(DT).to(tl.float32)   # rounded as stored
        else:
            u = tl.load(u_ptr + rd + vv[None, :]).to(tl.float32)        # [BT, BV] (stored in 16 bits)
            w1 = tl.load(w_ptr + rd + kk[None, :])
            w2 = tl.load(w_ptr + rd + D2 + kk[None, :])
        # vn = u - w S   (new values the state doesn't predict)
        vn = u - tl.dot(w1, S1h) - tl.dot(w2, S2h)
        vnh = vn.to(DT)
        # o = qd S + attn vn
        q1 = (tl.load(rowp, mask=tm, other=0.0).to(tl.float32) * sq[:, None]).to(DT)
        q2 = (tl.load(rowp + D2, mask=tm, other=0.0).to(tl.float32) * sq[:, None]).to(DT)
        o = tl.dot(q1, S1h) + tl.dot(q2, S2h) + tl.dot(attn, vnh)
        # S = cd S + kd^T vn
        k1 = (k1r * sk[:, None]).to(DT)
        k2 = (k2r * sk[:, None]).to(DT)
        S1 = S1 * cd + tl.dot(tl.trans(k1), vnh)
        S2 = S2 * cd + tl.dot(tl.trans(k2), vnh)
        optr = o_ptr + ((seq.to(tl.int64) * T + t[:, None]) * H + h) * D + vv[None, :]
        tl.store(optr, o.to(o_ptr.dtype.element_ty), mask=tm)
    sbase = state_ptr + (bh.to(tl.int64) * D + kk[:, None]) * D + vv[None, :]
    tl.store(sbase, S1.to(state_ptr.dtype.element_ty))         # fp32 for the slot; the backbone keeps 16 bits
    tl.store(sbase + D2 * D, S2.to(state_ptr.dtype.element_ty))


# Fused scan (see the scan kernel) for 2+ sequences. Measured on an L40S (Ada): with one sequence the chain of chunks
# decides and fused is 0.8-0.9x; from two sequences on the scan waits on memory, and fused is 1.0-1.5x (64 x 512: 1.48x).
# An L4 has 2.9x less memory bandwidth for 3x less compute, so it is at least as memory-bound: the same choice holds.
FUSE_MIN_SEQ_HEADS = 32


def _prefill_chunked(qkv, a, b, A_log, dt_bias, SA, state, fused=None):
    B, T, C = qkv.shape
    H = A_log.numel()
    D = C // (3 * H)
    BT = 32     # chunk size: the chunked form is exact for any size; 32 keeps every tile within a T4's 64 KB of shared memory
    n_chunks = triton.cdiv(T, BT)
    scale = D ** -0.5
    dev = qkv.device
    rows = B * H * n_chunks * BT
    if fused is None:
        fused = B * H >= FUSE_MIN_SEQ_HEADS
    attn = torch.empty(rows, BT, device=dev, dtype=qkv.dtype)
    tinv = torch.empty(rows, BT, device=dev, dtype=torch.float32)
    rq, rk, beta, gc = (torch.empty(rows, device=dev, dtype=torch.float32) for _ in range(4))
    cd = torch.empty(B * H * n_chunks, device=dev, dtype=torch.float32)
    gdn_prefill_inv_kernel[(n_chunks, B * H)](qkv, a, b, A_log, dt_bias, tinv, attn, rq, rk, beta, gc, cd,
                                              T, SA, n_chunks, _bucket(B * T), scale, H=H, D=D, BT=BT, HB=BT // 2, BDK=32)
    if fused:
        w = u = tinv                                               # not read (the scan makes w and u itself)
    else:
        w = torch.empty(rows, D, device=dev, dtype=qkv.dtype)      # scratch, per chunk
        u = torch.empty(rows, D, device=dev, dtype=qkv.dtype)
        prep_grid = lambda meta: (n_chunks * B * H * (D // meta["BD"]),)
        gdn_prefill_prep_kernel[prep_grid](qkv, tinv, rk, beta, gc, w, u, T, n_chunks, _bucket(B * T),
                                           H=H, D=D, BT=BT)
    o = torch.empty(B, T, H, D, device=dev, dtype=qkv.dtype)
    grid = lambda meta: (B * H * (D // meta["BV"]),)
    gdn_prefill_scan_kernel[grid](qkv, rq, rk, gc, beta, tinv, w, u, attn, cd, o, state, T, n_chunks, _bucket(B),
                                  _bucket(T), H=H, D=D, BT=BT, FUSED=fused)
    return o, state


# ---------------------------------------------------------------- 2. token by token
# For every token t (same recurrence as gdn_decode, see there for why o can use the old state):
#   S = decay * S;   d = beta * (v - S^T k);   o = S^T q + (k.q) d;   S = S + k d^T
# Tokens must be done in order, but the columns of S never interact. So one program = one (sequence, head) and a few
# columns of S, and it walks through all T tokens with its slice of S in registers: S never goes to memory in between.
# (FLA's fused_recurrent kernel also loops over tokens with a slice of S in registers; the thread/tile layout, the
# precomputed stats, the single pass over S and the early load of the next token are ours.)
# Kernel 1 (stats, all tokens in parallel): the 5 numbers per token that every column needs, computed once.
# Kernel 2 (steps): the loop over the tokens.

@triton.jit(do_not_specialize=["T", "SA"])
def gdn_prefill_stats_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, stat_ptr, T, SA, scale,
                             H: tl.constexpr, D: tl.constexpr, NT: tl.constexpr):
    """One program = NT tokens of one (sequence, head)."""
    seq = tl.program_id(0).to(tl.int64)
    h = tl.program_id(2)
    t = tl.program_id(1) * NT + tl.arange(0, NT)
    tm = t < T
    row = qkv_ptr + (seq * T + t[:, None]) * (3 * H * D) + h * D + tl.arange(0, D)[None, :]
    q = tl.load(row, mask=tm[:, None], other=0.0).to(tl.float32)
    k = tl.load(row + H * D, mask=tm[:, None], other=0.0).to(tl.float32)
    rq = tl.rsqrt(tl.sum(q * q, axis=1) + 1e-6) * scale          # l2norm(q) / sqrt(D) = q * rq
    rk = tl.rsqrt(tl.sum(k * k, axis=1) + 1e-6)                  # l2norm(k) = k * rk
    kq = tl.sum(k * q, axis=1)
    ab = (seq * T + t) * SA + h                                  # rows of a and b are SA apart (SA = H if contiguous)
    x = tl.load(a_ptr + ab, mask=tm, other=0.0).to(tl.float32) + tl.load(dtb_ptr + h)
    softplus = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    decay = tl.exp(-tl.exp(tl.load(alog_ptr + h)) * softplus)
    beta = tl.sigmoid(tl.load(b_ptr + ab, mask=tm, other=0.0).to(tl.float32))
    out = stat_ptr + ((seq * H + h) * T + t) * 8                 # 8 slots per token = 32 bytes: one small memory read
    tl.store(out + 0, decay, mask=tm)
    tl.store(out + 1, decay * rk, mask=tm)
    tl.store(out + 2, beta * rk, mask=tm)
    tl.store(out + 3, decay * rq, mask=tm)
    tl.store(out + 4, kq * rq, mask=tm)


# The tile shape decides which thread owns what. S is [RO, CO, RI, CI]: RO*CO = 32 threads (one warp), and each thread
# keeps a small patch of RI rows x CI columns. RO*RI = D rows, CO*CI = the columns of this program. The sums over the
# rows are then done first inside each thread (no communication) and after that across only RO threads.
@triton.autotune(
    configs=[triton.Config({"RO": ro, "CO": 32 // ro, "CI": ci}, num_warps=1, num_stages=1)
             for ro, ci in ((16, 2), (16, 4), (16, 8), (8, 4))],
    key=["batch_bucket", "len_bucket"],
)
@triton.jit(do_not_specialize=["T", "batch_bucket", "len_bucket"])
def gdn_prefill_steps_kernel(qkv_ptr, stat_ptr, o_ptr, state_ptr, T, batch_bucket, len_bucket,
                             H: tl.constexpr, D: tl.constexpr, RO: tl.constexpr, CO: tl.constexpr, CI: tl.constexpr):
    RI: tl.constexpr = D // RO
    C: tl.constexpr = 3 * H * D
    bh = tl.program_id(1)
    seq = (bh // H).to(tl.int64)
    h = bh % H
    ro = tl.arange(0, RO)[:, None, None, None]
    co = tl.arange(0, CO)[None, :, None, None]
    ri = tl.arange(0, RI)[None, None, :, None]
    ci = tl.arange(0, CI)[None, None, None, :]
    rows = ro * RI + ri + 0 * co                                 # [RO, CO, RI, 1] key dims (rows of S)
    cols = tl.program_id(0) * (CO * CI) + co * CI + ci + 0 * ro  # [RO, CO, 1, CI] value dims (my columns of S)
    qp = qkv_ptr + seq * T * C + h * D                           # q of token 0; k is H*D further, v 2*H*D further
    sp = stat_ptr + bh.to(tl.int64) * T * 8
    op = o_ptr + seq * T * (H * D) + h * D

    S = tl.zeros([RO, CO, RI, CI], dtype=tl.float32)
    next_q = tl.load(qp + rows)
    next_k = tl.load(qp + H * D + rows)
    next_v = tl.load(qp + 2 * H * D + cols)
    for t in range(0, T):
        q = next_q.to(tl.float32)
        k = next_k.to(tl.float32)
        v = next_v.to(tl.float32)
        # ask for the next token now: memory is slow to answer, and meanwhile we compute this token
        np = qp + tl.minimum(t + 1, T - 1).to(tl.int64) * C
        next_q = tl.load(np + rows)
        next_k = tl.load(np + H * D + rows)
        next_v = tl.load(np + 2 * H * D + cols)
        st = sp + t * 8
        decay = tl.load(st)
        decay_rk = tl.load(st + 1)
        beta_rk = tl.load(st + 2)
        decay_rq = tl.load(st + 3)
        kq = tl.load(st + 4)
        # S^T k and S^T q with raw k, q and the old S; the norms and the decay are plain factors, applied afterwards
        Sk = tl.sum(tl.sum(S * k, axis=2, keep_dims=True), axis=0, keep_dims=True)      # [1, CO, 1, CI]
        Sq = tl.sum(tl.sum(S * q, axis=2, keep_dims=True), axis=0, keep_dims=True)
        d = (v - decay_rk * Sk) * beta_rk                        # beta * (v - S^T k), times k's norm factor
        S = S * decay + k * d
        o = decay_rq * Sq + kq * d
        tl.store(op + t.to(tl.int64) * (H * D) + cols, o.to(o_ptr.dtype.element_ty))     # (all RO copies are equal)
    tl.store(state_ptr + bh.to(tl.int64) * D * D + rows * D + cols, S.to(state_ptr.dtype.element_ty))


def _prefill_steps(qkv, a, b, A_log, dt_bias, SA, state):
    B, T, C = qkv.shape
    H = A_log.numel()
    D = C // (3 * H)
    NT = 4
    stat = torch.empty(B * H * T, 8, device=qkv.device, dtype=torch.float32)
    gdn_prefill_stats_kernel[(B, triton.cdiv(T, NT), H)](qkv, a, b, A_log, dt_bias, stat, T, SA, D ** -0.5,
                                                         H=H, D=D, NT=NT, num_warps=1)
    o = torch.empty(B, T, H, D, device=qkv.device, dtype=qkv.dtype)
    grid = lambda meta: (D // (meta["CO"] * meta["CI"]), B * H)
    gdn_prefill_steps_kernel[grid](qkv, stat, o, state, T, _bucket(B), _bucket(T), H=H, D=D)
    return o, state


def gdn_prefill(qkv, a, b, A_log, dt_bias, state=None):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32).
    Backbone extras: a and b may be column slices of a wider tensor; `state` = where to write the final state."""
    B, T, C = qkv.shape
    H = A_log.numel()
    qkv = qkv.contiguous()                                   # (no copy when it already is)
    SA = _rows(a)
    if SA is None or b.stride() != a.stride():
        a, b = a.contiguous(), b.contiguous()
        SA = H
    if state is None:
        state = torch.empty(B, H, C // (3 * H), C // (3 * H), device=qkv.device, dtype=torch.float32)
    triton_has_tensor_cores = torch.cuda.get_device_capability(qkv.device)[0] >= 8
    if not triton_has_tensor_cores:
        o, _ = _prefill_steps(qkv, a, b, A_log, dt_bias, SA, state)
        return o, state
    fused = _pick_fused(qkv, a, b, A_log, dt_bias, SA, state)
    o, _ = _prefill_chunked(qkv, a, b, A_log, dt_bias, SA, state, fused=fused)
    return o, state


# Fused scan or prep + scan: which is faster depends on the GPU's balance of memory bandwidth and compute, not only on
# the shape (on an L40S one sequence prefers prep + scan; on a GPU with less bandwidth per SM, such as an L4, it may
# not). So, like Triton's autotuner, the first call of each size bucket times both on this GPU and remembers the faster
# one. What is remembered is a choice of algorithm per size bucket, never a result: every call computes everything.
_FUSED_CHOICE = {}


def _pick_fused(qkv, a, b, A_log, dt_bias, SA, state):
    B, T, _ = qkv.shape
    H = A_log.numel()
    if B * T < 2048:                                         # small: no measurable difference, use the simple rule
        return B * H >= FUSE_MIN_SEQ_HEADS
    key = (qkv.device.index, _bucket(B), _bucket(T))
    if key not in _FUSED_CHOICE:
        times = {}
        for fused in (False, True):
            _prefill_chunked(qkv, a, b, A_log, dt_bias, SA, state, fused=fused)      # compile + autotune first
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(3):
                _prefill_chunked(qkv, a, b, A_log, dt_bias, SA, state, fused=fused)
            end.record()
            end.synchronize()
            times[fused] = start.elapsed_time(end)
        _FUSED_CHOICE[key] = times[True] < times[False]
    return _FUSED_CHOICE[key]


# One program = one (sequence, head) pair and BV columns (value dims) of its 128x128 fp32 state S[k, v].
# Every column of S is independent in one decode step (kv[v], delta[v], S[:, v] and o[v] only touch column v),
# so we split the state by columns: each program reads its [128, BV] slice once, updates it in registers,
# writes it back once. The state (64 KB per head) is ~all of the memory traffic.
@triton.autotune(
    configs=[triton.Config({"BV": bv}, num_warps=w)
             for bv, w in ((8, 1), (16, 2), (32, 1), (32, 4), (64, 2), (64, 4), (64, 8), (128, 4), (128, 8))],
    # (1 warp + BV=8 = FLA's fused_recurrent choice; BV=128 = one program per head: fewest programs, longest rows)
    key=["size_bucket"],
    restore_value=["state_ptr"],          # in-place state: undo the autotune trial runs
)
@triton.jit(do_not_specialize=["SA", "size_bucket"])
def gdn_decode_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, state_ptr, o_ptr, SA, size_bucket, scale,
                      H: tl.constexpr, D: tl.constexpr, BV: tl.constexpr):
    bh = tl.program_id(0)                                    # = seq * H + head
    seq = bh // H
    h = bh % H
    kk = tl.arange(0, D)                                     # [D]  key dims (rows of S)
    vv = tl.program_id(1) * BV + tl.arange(0, BV)            # [BV] my value dims (columns of S)

    # q, k, v of this head: q = channels [h*D, h*D+D), k = +H*D, v = +2*H*D
    row = qkv_ptr + seq.to(tl.int64) * 3 * H * D
    q = tl.load(row + h * D + kk).to(tl.float32)
    k = tl.load(row + H * D + h * D + kk).to(tl.float32)
    v = tl.load(row + 2 * H * D + h * D + vv).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * scale   # l2norm(q) / sqrt(D)
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)           # l2norm(k)

    # per-head scalars: decay g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)
    x = tl.load(a_ptr + seq * SA + h).to(tl.float32) + tl.load(dtb_ptr + h)    # rows of a, b: SA apart
    softplus = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))     # same threshold as torch's softplus
    g = -tl.exp(tl.load(alog_ptr + h)) * softplus
    beta = tl.sigmoid(tl.load(b_ptr + seq * SA + h).to(tl.float32))

    # the recurrence on my [D, BV] slice, all fp32 in registers
    sp = state_ptr + bh.to(tl.int64) * D * D + kk[:, None] * D + vv[None, :]   # columns contiguous -> coalesced
    S = tl.load(sp) * tl.exp(g)                              # 1. decay
    # both reductions read the SAME decayed S, so they can run side by side (no second dependent pass):
    #   o = (S + k delta^T)^T q = S^T q + (k.q) delta
    kv = tl.sum(S * k[:, None], axis=0)                      # [BV]  (S^T k)[v]
    sq = tl.sum(S * q[:, None], axis=0)                      # [BV]  (S^T q)[v]
    delta = (v - kv) * beta
    o = sq + tl.sum(k * q, axis=0) * delta                   # 3. o = S_new^T q without re-reading S_new
    S = S + k[:, None] * delta[None, :]                      # 2. delta-rule update (rank-1)
    tl.debug_barrier()                                       # all reads of the old state done before writing
    tl.store(sp, S.to(state_ptr.dtype.element_ty))           # fp32 here; the backbone may keep its state in 16 bits
    tl.store(o_ptr + bh.to(tl.int64) * D + vv, o.to(o_ptr.dtype.element_ty))


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """qkv [B,C] bf16, a/b [B,H] bf16, A_log/dt_bias [H] fp32, state [B,H,D,D] fp32 (update in place) -> o [B,H,D] bf16."""
    B = qkv.shape[0]
    H = A_log.numel()
    D = qkv.shape[1] // (3 * H)
    qkv = qkv.contiguous()                                   # (no copy when it already is)
    SA = _rows(a)                                            # the backbone passes column slices of a wider tensor
    if SA is None or b.stride() != a.stride():
        a, b = a.contiguous(), b.contiguous()
        SA = H
    o = torch.empty(B, H, D, device=qkv.device, dtype=qkv.dtype)
    grid = lambda meta: (B * H, triton.cdiv(D, meta["BV"]))
    gdn_decode_kernel[grid](qkv, a, b, A_log, dt_bias, state, o, SA, _bucket(B), D ** -0.5, H=H, D=D)
    return o


# One program = ROWS whole rows: one mean per row, then everything elementwise in the same pass.
# ROWS = rows per program, num_warps = groups of 32 threads per program.
@triton.autotune(
    configs=[triton.Config({"ROWS": r}, num_warps=w)
             for r, w in ((1, 1), (4, 1), (4, 8), (8, 2), (8, 8), (16, 1))],
    key=["size_bucket"],
)
@triton.jit(do_not_specialize=["N","SZ","size_bucket"])
def my_kernel(x_ptr,z_ptr,y_ptr,w_ptr,eps,N,SZ,size_bucket,D:tl.constexpr,ROWS:tl.constexpr,ZH:tl.constexpr):
    pid=tl.program_id(0)                        # one program = one tile of ROWS rows
    r0=tl.arange(0,ROWS)                        # [ROWS]  row number inside the tile
    rows=pid*ROWS+r0                            # [ROWS]  which rows this program owns
    cols=tl.arange(0,D)                         # [D]     0..127
    offs=pid.to(tl.int64)*ROWS*D+(r0[:,None]*D+cols[None,:])   # [ROWS, D] memory position of every element (int64)
    mask=rows[:,None]<N                         # [ROWS, 1] last tile may run past row N-1
    x=tl.load(x_ptr+offs,mask=mask,other=0.0).to(tl.float32)
    if ZH==1:                                   # plain [N, D] z (compile-time choice): same offsets as x
        zoffs=offs
    else:                                       # z [B, T, ZH*D]: row r = token r // ZH, head r % ZH
        zoffs=(rows//ZH).to(tl.int64)[:,None]*SZ+((rows%ZH)*D)[:,None]+cols[None,:]
    z=tl.load(z_ptr+zoffs,mask=mask,other=0.0).to(tl.float32)
    w=tl.load(w_ptr+cols)                       # [D] same weight for every row
    x_sq=x*x                                    # keep x untouched, we need it below
    mean_sq=tl.sum(x_sq,axis=1)/D               # [ROWS] one mean per row (sum across columns)
    r=tl.rsqrt(mean_sq+eps)                     # [ROWS]
    silu_z=z*tl.sigmoid(z)
    y=w[None,:]*x*r[:,None]*silu_z              # broadcast: w per column, r per row
    tl.store(y_ptr+offs,y.to(y_ptr.dtype.element_ty),mask=mask)


def gated_rmsnorm(x, z, weight, eps):
    """x/z [N,D] bf16, weight [D] fp32, eps float -> y [N,D] bf16.
    Backbone extra: z may also be [B, T, H*D] (a column slice of a wider tensor), row r of x pairing with token
    r // H, head r % H of z; it is then read in place instead of being copied out first."""
    x=x.contiguous()
    N,D=x.shape
    y=torch.empty(N,D,device=x.device,dtype=x.dtype)
    ZH,SZ=1,D                                   # plain [N, D]: one "head" per row, rows D apart
    if z.dim()==3:
        ZH,SZ=z.shape[-1]//D,_rows(z)
        if SZ is None:
            z=z.contiguous()
            SZ=z.shape[-1]
    else:
        z=z.contiguous()
    grid=lambda meta: (triton.cdiv(N,meta["ROWS"]),)   # grid depends on the ROWS autotune picks
    my_kernel[grid](x,z,y,weight,eps,N,SZ,_bucket(N),D=D,ZH=ZH)
    return y


# ---------------------------------------------------------------------------------------------------------------
# Part 2: the backbone lives in fast_backbone.py (next to this file); it uses the five kernels above.
from fast_backbone import FastBackbone                                         # noqa: E402
from gdnbench.slots import Slots                                               # noqa: E402


class Backbone(FastBackbone):
    def __init__(self, weights, dims):
        super().__init__(weights, dims, Slots(conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm))
