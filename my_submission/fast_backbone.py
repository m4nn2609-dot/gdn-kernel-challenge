"""Part 2: the fast Qwen3.5-0.8B backbone (contract: GDN_Kernel_Challenge.pdf, section 4).

What is different from the organizers' pipeline (gdnbench/model.py); the math is the same:
  1. Matmuls run in fp16 instead of bf16. Turing GPUs (T4) have tensor cores for fp16 but not for bf16, and on newer
     GPUs both are equally fast. The residual stream and all norms stay in fp32, so nothing accumulates in fp16.
  2. Projections that read the same input are one matmul: qkv+z+b+a, q+k+v, gate+up. The kernels read the column
     slices of that output (and write the decode states) in place, so nothing is copied out first.
  3. Small steps between matmuls are fused Triton kernels: "residual add + RMSNorm" and "silu(gate) * up".
  4. One decode step is recorded once as a CUDA graph and then replayed, so Python and per-kernel launch cost vanish.
     A graph needs fixed addresses, so the KV cache, conv state, delta-rule state, position and token ids live in
     preallocated buffers (DecodeState). The graph stores WHAT to run, never results: every replay recomputes all.
  5. Matmuls with few vectors (decode, batch <= SMALL_M) use 8-bit copies of the weights: there the time goes into
     reading the weights from memory, and 8 bits are half the bytes of fp16. One vector: a matrix-vector kernel. 2 to
     SMALL_M vectors: a matmul kernel that turns the 8-bit weights back into fp16 in registers and uses the tensor
     cores (only on GPUs where Triton has them, sm_80+); for matrices with few rows it splits the columns over several
     programs and add_rmsnorm adds the partial sums. More vectors per step: fp16 matmuls are faster.
  6. The delta-rule state kept between decode steps is stored in fp16 (the kernels compute in fp32 and round when they
     store it). With batch 64 this state is most of the bytes a decode step moves, so storing half the bytes
     makes the step faster.
  7. Big prefills run in slices of the batch (whole sequences, at most PREFILL_TOKENS tokens per slice): batch 64 x
     4096 tokens fits in memory, and with ~4096 tokens per slice the results passed between kernels mostly stay in the
     L2 cache (measured on Ada: 8 x 4096 prefill 15% faster than with 16384-token slices).
  8. The KV cache is int8 with one scale per token and head (half the bytes of fp16). Decode attention is one Triton
     kernel pair (flash-decoding, see attn_decode): it reads each cached K/V row once,
     only up to the current position, and on sm_80+ prefill attention lets flash attention share k/v heads itself.
  9. Decode keeps the delta-rule state as a checkpoint plus a replay buffer of the last tokens' inputs (ReplaySSM,
     see gdn_replay_kernel): from batch REPLAY_MIN_B on, the state is read every step but written back only every
     REPLAY tokens (measured on an L40S: decode 8% faster at batch 32 and 64).
 10. Batch-1 decode reads the next weights into L2 on a second stream while the small kernels between two matvecs
     run (memory is idle then), so the next matvec finds them in L2 (see l2_prefetch). Measured on an L40S: decode
     batch 1 10% faster. The read-ahead kernel is kept small (SMS // 4 programs): with one program per SM it slowed
     the small kernels it ran beside by as much as it saved.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

FP16 = torch.float16
PREFILL_TOKENS = 4096           # at most this many tokens (batch x length) go through the layers at once (see point 7)
CAP_STEP = 64                   # KV-cache length is rounded up to a multiple of this
GROUP = 32                      # 8-bit weights: this many neighbouring weights of a row share one scale
SSM_DTYPE = torch.float16       # type of the delta-rule state kept between decode steps (point 6 above)
SMALL_M = 64                    # up to this many vectors per matmul use the 8-bit weights (with tensor cores)
REPLAY = 16                     # decode: the delta-rule state is written back once every REPLAY tokens (see point 9)
REPLAY_MIN_B = 8                # ... from this batch size on (batch 1 measured 1% slower with it: the state is tiny there)
TENSOR_CORES = torch.cuda.get_device_capability()[0] >= 8   # Triton's tl.dot uses tensor cores from Ampere (sm_80) on
SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count   # read only, to size grids
PREFETCH_MAX_B = 8              # decode below this batch: the next weights are read into L2 early (see l2_prefetch)
PF_MB = (6.0, 3.0, 4.0)         # MB read ahead in the 3 gaps of a layer (after inp, after out, after down), see _pf_plan
PF_PROGS = max(8, SMS // 4)     # programs of the read-ahead kernel: few, so it does not crowd the small kernels beside it
PF_WHERE = ("inp", "out", "down")   # the gaps used (measured on an L40S: all 3, with these sizes, was the fastest)


# ---------------------------------------------------------------- fused kernels between the matmuls
@triton.jit
def add_rmsnorm_kernel(h_ptr, x_ptr, w_ptr, y_ptr, N, eps,
                       D: tl.constexpr, ROWS: tl.constexpr, ADD: tl.constexpr, S: tl.constexpr):
    """h += x (fp32 residual, in place; skipped if not ADD), then y = h / rms(h) * (1 + w) in fp16.
    x may be S partial sums of a split matmul ([S, N, D], see Linear): they are added up here.
    One program = ROWS full rows, because the mean needs the whole row."""
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, D)
    off = r[:, None] * D + c[None, :]
    m = r[:, None] < N
    h = tl.load(h_ptr + off, mask=m, other=0.0)
    if ADD:
        for i in tl.static_range(S):
            h += tl.load(x_ptr + i * N * D + off, mask=m, other=0.0).to(tl.float32)
        tl.store(h_ptr + off, h, mask=m)
    inv_rms = tl.rsqrt(tl.sum(h * h, axis=1) / D + eps)
    w = tl.load(w_ptr + c)
    tl.store(y_ptr + off, (h * inv_rms[:, None] * (1.0 + w[None, :])).to(tl.float16), mask=m)


@triton.jit
def _glu(g, u):
    """silu(g) * u, computed and rounded exactly like silu_mul_kernel (fp32, clamped to the fp16 range, -> fp16)."""
    g = g.to(tl.float32)
    return tl.minimum(tl.maximum(g * tl.sigmoid(g) * u.to(tl.float32), -65504.0), 65504.0).to(tl.float16)


@triton.jit
def silu_mul_kernel(gu_ptr, y_ptr, N, M: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
    """y = silu(gate) * up, where each input row is [gate (M) | up (M)]. Clamped to the fp16 range: no inf."""
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.program_id(1) * COLS + tl.arange(0, COLS)
    m = (r[:, None] < N) & (c[None, :] < M)
    src = gu_ptr + r[:, None].to(tl.int64) * (2 * M) + c[None, :]
    y = _glu(tl.load(src, mask=m, other=0.0), tl.load(src + M, mask=m, other=0.0))
    tl.store(y_ptr + r[:, None].to(tl.int64) * M + c[None, :], y, mask=m)


@triton.autotune(
    configs=[triton.Config({"ROWS": r}, num_warps=w) for r, w in ((1, 1), (2, 1), (2, 2), (4, 2), (4, 4), (8, 4))],
    key=["R", "C", "GLU"],   # one choice per matrix shape (6 shapes in this model), made on the GPU it runs on
)
@triton.jit
def int8_matvec_kernel(x_ptr, q_ptr, s_ptr, y_ptr, R, C: tl.constexpr, STRIP: tl.constexpr, GROUP: tl.constexpr,
                       ROWS: tl.constexpr, GLU: tl.constexpr):
    """y = W x, where W[r, c] = q[r, c] * s[r, c // GROUP]. One program = ROWS rows of W = ROWS numbers of y.
    The rows are read in strips of STRIP columns: a tile must be a power of 2, and one matrix has 3584 = 7 * 512 columns.
    Few rows per program = many small programs; more rows = fewer, bigger ones with more loads in flight each. Which is
    faster depends on the GPU, so autotune picks.
    GLU: x is [gate | up] (2C numbers) and the input is silu(gate) * up, made here (no separate silu_mul kernel)."""
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)                            # [ROWS] my rows
    rm = r < R
    g = tl.arange(0, STRIP // GROUP)                                            # the groups of a strip
    c = g[:, None] * GROUP + tl.arange(0, GROUP)[None, :]                       # [groups, GROUP] the columns of a strip
    y = tl.zeros([ROWS], dtype=tl.float32)
    for start in tl.static_range(0, C, STRIP):
        q = tl.load(q_ptr + r[:, None, None].to(tl.int64) * C + start + c[None], mask=rm[:, None, None], other=0)
        if GLU:
            x = _glu(tl.load(x_ptr + start + c), tl.load(x_ptr + C + start + c)).to(tl.float32)
        else:
            x = tl.load(x_ptr + start + c).to(tl.float32)
        s = tl.load(s_ptr + (r[:, None].to(tl.int64) * C + start) // GROUP + g[None, :], mask=rm[:, None], other=0.0)
        y += tl.sum(tl.sum(q.to(tl.float32) * x[None], axis=2) * s.to(tl.float32), axis=1)   # scale once per group
    tl.store(y_ptr + r, y.to(tl.float16), mask=rm)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w, num_stages=s)
             for bn, bk, w, s in ((16, 128, 2, 3), (32, 128, 4, 3), (64, 128, 4, 3), (32, 256, 4, 3),
                                  (64, 64, 4, 4), (128, 64, 8, 3))],
    key=["BM", "R", "C", "KS"],
)
@triton.jit(do_not_specialize=["M"])
def int8_matmul_kernel(x_ptr, q_ptr, s_ptr, y_ptr, M, R, C: tl.constexpr, GROUP: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, KS: tl.constexpr):
    """y = x W^T for a few rows of x (M <= BM <= 64), W[r, c] = q[r, c] * s[r, c // GROUP].
    One program = BN rows of W (= BN outputs) for all M rows of x, over KS of the C columns (program axis 1 picks
    which KS; KS = C: all of them). Each weight tile is read from memory once, as 8 bits, turned back into fp16 in
    registers, and multiplied on the tensor cores (tl.dot). With KS < C each piece writes its own partial sum (fp32),
    and the next kernel adds them up: matrices with few rows (R = 1024) then still get enough programs to keep every
    SM busy, instead of 32 programs each walking the whole row.
    C must be a multiple of every BK in the config list (256); the caller checks. In this model C = 1024, 2048, 3584."""
    NG: tl.constexpr = BK // GROUP
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    m = tl.arange(0, BM)
    kk = tl.arange(0, BK)
    g = tl.arange(0, NG)
    j = tl.arange(0, GROUP)
    nm = n < R
    mm = m < M
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    qrow = q_ptr + n[:, None, None].to(tl.int64) * C + g[None, :, None] * GROUP + j[None, None, :]   # [BN, NG, GROUP]
    srow = s_ptr + n[:, None].to(tl.int64) * (C // GROUP) + g[None, :]                               # [BN, NG]
    k_first = tl.program_id(1) * KS
    for k0 in range(k_first, k_first + KS, BK):
        x = tl.load(x_ptr + m[:, None] * C + k0 + kk[None, :], mask=mm[:, None], other=0.0)
        q = tl.load(qrow + k0, mask=nm[:, None, None], other=0)
        s = tl.load(srow + k0 // GROUP, mask=nm[:, None], other=0.0)                                # one per group
        w = tl.reshape(q.to(tl.float16) * s.to(tl.float16)[:, :, None], [BN, BK])     # the weights, back in fp16
        acc += tl.dot(x, tl.trans(w))
    yp = y_ptr + tl.program_id(1) * M * R + m[:, None] * R + n[None, :]       # piece i -> partial sum i
    tl.store(yp, acc.to(y_ptr.dtype.element_ty), mask=mm[:, None] & nm[None, :])


# ---------------------------------------------------------------- attention: q/k norm + RoPE + KV cache in one kernel
# The projection output p holds, per token: [q head 0 | gate 0 | q head 1 | gate 1 | ... | k heads | v heads].
# One program = one row of 256 numbers (one head of one token): q and k rows get the zero-centred RMSNorm (fp32,
# times 1 + weight) and the rotary embedding on their first RD channels, then go to fp16; q rows go to q_out
# [B, NH, T, HD] (the layout attention reads), k and v rows go straight into the KV cache at their position.
# This replaces ~20 small PyTorch ops per attention layer (norm, cat, transpose, casts, cache writes).
# The KV cache is int8 with one fp32 scale per (token, kv head) row: scale = max|row| / 127, value = round(row / scale)
# (per-token int8 KV as in KIVI, Liu et al., arXiv 2402.02750; measured on the dev set: top-1 99.53% vs 99.65% with
# fp16). In prefill the same k and v also go, unrounded, to kt / vt for this prefill's own attention.
# RoPE: out[d] = x[d] cos(f_d) - x[d + RD/2] sin(f_d) for d < RD/2, x[d] cos(f_d) + x[d - RD/2] sin(f_d) for
# RD/2 <= d < RD, f_d = pos * inv_freq[d mod RD/2] (the same as rotate_half); the partner element is simply loaded again.
@triton.jit
def _store_int8_row(c_ptr, s_ptr, y):
    """Store a row as int8 values and one scale = max|y| / 127 (0 for an all-zero row)."""
    sc = tl.max(tl.abs(y), axis=0) / 127.0
    qv = tl.where(sc > 0, tl.floor(y / sc + 0.5), 0.0)
    tl.store(c_ptr, tl.minimum(tl.maximum(qv, -127.0), 127.0).to(tl.int8))
    tl.store(s_ptr, sc)


@triton.jit
def attn_prep_kernel(p_ptr, qw_ptr, kw_ptr, invf_ptr, pos_ptr, q_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, kt_ptr, vt_ptr,
                     T, row0, cap, SP, eps,
                     NH: tl.constexpr, KH: tl.constexpr, HD: tl.constexpr, RD: tl.constexpr, DECODE: tl.constexpr):
    tok = tl.program_id(0)                                      # = b * T + t
    j = tl.program_id(1)                                        # q heads, then k heads, then v heads
    b = tok // T
    t = tok % T
    if DECODE:
        at = tl.load(pos_ptr)                                   # position of the new token (on the GPU: graph-safe)
    else:
        at = t.to(tl.int64)
    d = tl.arange(0, HD)
    row = p_ptr + tok.to(tl.int64) * SP
    if j < NH + KH:
        if j < NH:
            src = row + j * 2 * HD
            w_ptr = qw_ptr
        else:
            src = row + 2 * NH * HD + (j - NH) * HD
            w_ptr = kw_ptr
        H2: tl.constexpr = RD // 2
        ri = tl.where(d < H2, d + H2, tl.where(d < RD, d - H2, d))        # the rotation partner of each channel
        x = tl.load(src + d).to(tl.float32)
        xr = tl.load(src + ri).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / HD + eps)
        xn = x * inv * tl.load(w_ptr + d)
        xrn = xr * inv * tl.load(w_ptr + ri)
        f = at.to(tl.float32) * tl.load(invf_ptr + d % H2)
        y = tl.where(d < RD, xn * tl.cos(f) + tl.where(d < H2, -xrn, xrn) * tl.sin(f), xn)
        if j < NH:
            tl.store(q_ptr + ((b * NH + j) * T + t).to(tl.int64) * HD + d, y.to(q_ptr.dtype.element_ty))
        else:
            crow = ((b + row0) * KH + j - NH).to(tl.int64) * cap + at          # this row's place in the cache
            _store_int8_row(kc_ptr + crow * HD + d, ks_ptr + crow, y)
            if not DECODE:
                tl.store(kt_ptr + ((b * KH + j - NH) * T + t).to(tl.int64) * HD + d, y.to(kt_ptr.dtype.element_ty))
    else:                                                       # v: no norm, no RoPE
        v = tl.load(row + 2 * NH * HD + KH * HD + (j - NH - KH) * HD + d)
        crow = ((b + row0) * KH + j - NH - KH).to(tl.int64) * cap + at
        _store_int8_row(vc_ptr + crow * HD + d, vs_ptr + crow, v.to(tl.float32))
        if not DECODE:
            tl.store(vt_ptr + ((b * KH + j - NH - KH) * T + t).to(tl.int64) * HD + d, v)


@triton.jit
def attn_gate_kernel(o_ptr, p_ptr, y_ptr, T, SP, NH: tl.constexpr, HD: tl.constexpr):
    """y[b, t, h*HD + d] = o[b, h, t, d] * sigmoid(gate[b, t, h, d]) in fp32 -> fp16: the output gate, written in the
    [B, T, NH*HD] layout the out projection reads (one program = one head of one token)."""
    tok = tl.program_id(0)
    h = tl.program_id(1)
    b = tok // T
    t = tok % T
    d = tl.arange(0, HD)
    o = tl.load(o_ptr + ((b * NH + h) * T + t).to(tl.int64) * HD + d).to(tl.float32)
    g = tl.load(p_ptr + tok.to(tl.int64) * SP + h * 2 * HD + HD + d).to(tl.float32)
    tl.store(y_ptr + (tok.to(tl.int64) * NH + h) * HD + d, (o * tl.sigmoid(g)).to(y_ptr.dtype.element_ty))


# ---------------------------------------------------------------- decode attention (one new token per sequence)
# The same math as softmax(q K^T * scale) V over the cached positions 0..pos, in the "flash-decoding" form: the cache is
# cut into pieces of CH positions, one program per (sequence, kv head, piece) walks its piece in tiles of BN positions
# with an online softmax (running max m, running sum l, running weighted sum acc), then a second kernel merges the
# pieces. Each cached K and V row is read exactly once, and only up to the current position (pos is read on the GPU, so
# the CUDA graph stays valid while it grows). The G query heads that share a kv head are done together, as the rows of
# one tile (padded to GP = 16 rows, the smallest tile tl.dot takes).
# (Online softmax: FlashAttention, Dao et al.; splitting the cache over programs: "Flash-Decoding", Dao et al. 2023.)
@triton.autotune(
    configs=[triton.Config({"BN": bn}, num_warps=w, num_stages=st)
             for bn, w, st in ((32, 4, 2), (32, 4, 3), (64, 4, 2), (64, 8, 2), (32, 8, 3), (64, 4, 1))],
    key=["BKH", "NSP"],
)
@triton.jit(do_not_specialize=["cap", "CH"])
def attn_decode_kernel(q_ptr, k_ptr, v_ptr, ks_ptr, vs_ptr, pos_ptr, m_ptr, l_ptr, a_ptr, cap, CH, scale, BKH, NSP,
                       G: tl.constexpr, GP: tl.constexpr, HD: tl.constexpr, BN: tl.constexpr):
    bk = tl.program_id(0)                                       # = sequence * KH + kv head
    sp = tl.program_id(1)                                       # which piece of the cache
    pos = tl.load(pos_ptr).to(tl.int32)                         # valid positions: 0..pos
    gq = tl.arange(0, GP)
    d = tl.arange(0, HD)
    q = tl.load(q_ptr + (bk * G + gq)[:, None] * HD + d[None, :], mask=(gq < G)[:, None], other=0.0)
    q = (q.to(tl.float32) * scale).to(tl.float16)              # [GP, HD], padded rows are 0
    m = tl.full([GP], float("-inf"), tl.float32)
    l = tl.zeros([GP], dtype=tl.float32)
    acc = tl.zeros([GP, HD], dtype=tl.float32)
    base = bk.to(tl.int64) * cap * HD
    start = sp * CH
    end = tl.minimum(start + CH, pos + 1)                       # pieces past pos do nothing
    for n0 in range(start, end, BN):
        n = n0 + tl.arange(0, BN)
        nm = n < end
        off = base + n[:, None].to(tl.int64) * HD + d[None, :]
        srow = bk.to(tl.int64) * cap + n                                       # the rows' scales
        k = tl.load(k_ptr + off, mask=nm[:, None], other=0).to(tl.float16)    # [BN, HD] int8 values, exact in fp16
        ksc = tl.load(ks_ptr + srow, mask=nm, other=0.0)
        s = tl.where(nm[None, :], tl.dot(q, tl.trans(k)) * ksc[None, :], float("-inf"))   # (q . k8) * scale_k
        m_new = tl.maximum(m, tl.max(s, axis=1))
        alpha = tl.exp(m - m_new)                                              # rescales what came before
        p = tl.exp(s - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        v = tl.load(v_ptr + off, mask=nm[:, None], other=0).to(tl.float16)
        vsc = tl.load(vs_ptr + srow, mask=nm, other=0.0)
        acc = acc * alpha[:, None] + tl.dot((p * vsc[None, :]).to(tl.float16), v)  # sum_j p_j scale_vj v8_j
        m = m_new
    out = (bk * tl.num_programs(1) + sp) * G + gq                # only the G real rows (the rest is padding)
    tl.store(m_ptr + out, m, mask=gq < G)
    tl.store(l_ptr + out, l, mask=gq < G)
    tl.store(a_ptr + out[:, None].to(tl.int64) * HD + d[None, :], acc, mask=(gq < G)[:, None])


@triton.jit
def attn_merge_kernel(m_ptr, l_ptr, a_ptr, o_ptr, NSP, G: tl.constexpr, HD: tl.constexpr, SP: tl.constexpr):
    """o = sum_i e^(m_i - M) acc_i / sum_i e^(m_i - M) l_i over the pieces i (M = max m_i). One program = one head."""
    pid = tl.program_id(0)                                      # = sequence * NH + head
    bk = pid // G
    i = tl.arange(0, SP)
    im = i < NSP
    row = (bk * NSP + i) * G + pid % G
    m = tl.load(m_ptr + row, mask=im, other=float("-inf"))
    w = tl.where(m > float("-inf"), tl.exp(m - tl.max(m, axis=0)), 0.0)       # empty pieces weigh 0
    l = tl.load(l_ptr + row, mask=im, other=0.0)
    d = tl.arange(0, HD)
    a = tl.load(a_ptr + row[:, None].to(tl.int64) * HD + d[None, :], mask=im[:, None], other=0.0)
    o = tl.sum(a * w[:, None], axis=0) / tl.sum(l * w, axis=0)
    tl.store(o_ptr + pid.to(tl.int64) * HD + d, o.to(o_ptr.dtype.element_ty))


def attn_decode(q, K, V, Ks, Vs, pos, scale):
    """q [B, NH, 1, HD] fp16, K/V caches [B, KH, cap, HD] int8 with scales Ks/Vs [B, KH, cap] fp32, pos [1] (valid
    positions 0..pos) -> [B, NH, 1, HD]."""
    B, KH, cap, HD = K.shape
    NH = q.shape[1]
    G = NH // KH
    nsp = max(1, min(32, triton.cdiv(4 * SMS, B * KH), triton.cdiv(cap, 64)))   # enough programs for every SM
    CH = triton.cdiv(triton.cdiv(cap, nsp), 64) * 64             # positions per piece (a multiple of every BN tried)
    nsp = triton.cdiv(cap, CH)
    m = torch.empty(B * KH * nsp * G, device=q.device, dtype=torch.float32)
    l = torch.empty_like(m)
    a = torch.empty(B * KH * nsp * G, HD, device=q.device, dtype=torch.float32)
    attn_decode_kernel[(B * KH, nsp)](q, K, V, Ks, Vs, pos, m, l, a, cap, CH, scale, B * KH, nsp, G=G, GP=16, HD=HD)
    o = torch.empty(B, NH, 1, HD, device=q.device, dtype=q.dtype)
    attn_merge_kernel[(B * NH,)](m, l, a, o, nsp, G=G, HD=HD, SP=max(2, triton.next_power_of_2(nsp)), num_warps=4)
    return o


# ---------------------------------------------------------------- decode delta rule with a replay buffer (ReplaySSM)
# ReplaySSM (Liou, Nover, Naik, Skliar, Shovkun, Shahaf, Dao, "ReplaySSM: Cache SSM Inputs, Not State", arXiv
# 2610.13778, 2026): a decode step must read the whole 128x128 state of every head, but it need not write it back.
# Keep a checkpoint S0 and, for the n tokens since, their (u_j, k_j, g_j) with u_j = beta_j (v_j - S_j^T k_j). Then
#   S_n = e^(g_0 + .. + g_(n-1)) S0  +  sum_j e^(g_(j+1) + .. + g_(n-1)) k_j u_j^T
# is rebuilt on-chip (one small matmul over the buffer), the new token is processed exactly as in gdn_decode, and only
# its (u, k, g) is appended: the state goes back to memory once every REPLAY tokens (when the buffer is full), which
# roughly halves the state's memory traffic. The checkpoint is rounded to 16 bits only at those write-backs, instead of
# at every step. The buffer fill n lives on the GPU (nbuf), so the CUDA graph replays it unchanged.
# (The kernel, its layout and the in-graph counter are ours; the method is the paper's.)
@triton.autotune(
    configs=[triton.Config({"BV": bv}, num_warps=w) for bv, w in ((16, 2), (32, 2), (32, 4), (64, 4), (64, 8))],
    key=["NBH"],
    restore_value=["s0_ptr", "ru_ptr", "rk_ptr", "rg_ptr"],   # autotune trial runs write these: undo them
)
@triton.jit
def gdn_replay_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, s0_ptr, ru_ptr, rk_ptr, rg_ptr, n_ptr, o_ptr,
                      SA, NBH, scale, H: tl.constexpr, D: tl.constexpr, L: tl.constexpr, BV: tl.constexpr):
    bh = tl.program_id(0)                                    # = seq * H + head
    seq = bh // H
    h = bh % H
    kk = tl.arange(0, D)                                     # key dims (rows of S)
    vv = tl.program_id(1) * BV + tl.arange(0, BV)            # my value dims (columns of S)
    jj = tl.arange(0, L)                                     # buffer slots
    n = tl.load(n_ptr)                                       # tokens in the buffer: 0..L-1
    row = qkv_ptr + seq.to(tl.int64) * 3 * H * D
    q = tl.load(row + h * D + kk).to(tl.float32)
    k = tl.load(row + H * D + h * D + kk).to(tl.float32)
    v = tl.load(row + 2 * H * D + h * D + vv).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * scale  # l2norm(q) / sqrt(D)
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)          # l2norm(k)
    x = tl.load(a_ptr + seq * SA + h).to(tl.float32) + tl.load(dtb_ptr + h)
    g = -tl.exp(tl.load(alog_ptr + h)) * tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    beta = tl.sigmoid(tl.load(b_ptr + seq * SA + h).to(tl.float32))
    # rebuild S_n on my columns from the checkpoint and the buffer
    jm = jj < n
    bb = bh.to(tl.int64) * L                                 # this head's first buffer slot
    G = tl.load(rg_ptr + bb + jj, mask=jm, other=0.0)        # g_j
    gsum = tl.sum(G, axis=0)
    cj = tl.where(jm, tl.exp(gsum - tl.cumsum(G, axis=0)), 0.0)          # e^(g_(j+1) + .. + g_(n-1))
    Kb = tl.load(rk_ptr + (bb + jj)[:, None] * D + kk[None, :], mask=jm[:, None], other=0.0).to(tl.float32)
    Ub = tl.load(ru_ptr + (bb + jj)[:, None] * D + vv[None, :], mask=jm[:, None], other=0.0).to(tl.float32)
    sp = s0_ptr + bh.to(tl.int64) * D * D + kk[:, None] * D + vv[None, :]
    S = tl.load(sp).to(tl.float32) * tl.exp(gsum) + tl.dot(tl.trans(Kb * cj[:, None]), Ub, input_precision="ieee")
    # the new token, exactly as in gdn_decode
    S = S * tl.exp(g)
    kv = tl.sum(S * k[:, None], axis=0)                      # (S^T k)[v]
    sq = tl.sum(S * q[:, None], axis=0)                      # (S^T q)[v]
    delta = (v - kv) * beta                                  # = this token's u
    o = sq + tl.sum(k * q, axis=0) * delta
    if n == L - 1:                                           # buffer full: write the state back, start a new buffer
        tl.debug_barrier()                                   # every read of the old checkpoint is done
        tl.store(sp, (S + k[:, None] * delta[None, :]).to(s0_ptr.dtype.element_ty))
    else:                                                    # append (u, k, g) to the buffer
        tl.store(ru_ptr + (bb + n) * D + vv, delta.to(ru_ptr.dtype.element_ty))
        if tl.program_id(1) == 0:                            # k and g are the same for all column blocks
            tl.store(rk_ptr + (bb + n) * D + kk, k.to(rk_ptr.dtype.element_ty))
            tl.store(rg_ptr + bb + n, g)
    tl.store(o_ptr + bh.to(tl.int64) * D + vv, o.to(o_ptr.dtype.element_ty))


def gdn_replay(qkv, a, b, A_log, dt_bias, s0, ru, rk, rg, nbuf):
    """One decode step of the delta rule with the replay buffer. qkv [B, 3HD] (after the conv), a/b [B, H] (rows may
    be further apart than H), s0 [B,H,D,D] checkpoint, ru/rk [B,H,REPLAY,D], rg [B,H,REPLAY], nbuf [1] -> o [B,H,D].
    The caller advances nbuf (mod REPLAY) once per step, after all layers."""
    B = qkv.shape[0]
    H = A_log.numel()
    D = qkv.shape[1] // (3 * H)
    o = torch.empty(B, H, D, device=qkv.device, dtype=qkv.dtype)
    grid = lambda meta: (B * H, D // meta["BV"])
    gdn_replay_kernel[grid](qkv, a, b, A_log, dt_bias, s0, ru, rk, rg, nbuf, o, a.stride(0), B * H, D ** -0.5,
                            H=H, D=D, L=REPLAY)
    return o


# ---------------------------------------------------------------- reading weights into L2 ahead of use (batch-1 decode)
# A batch-1 decode step is a chain of matvecs (they read 750 MB of 8-bit weights, at the memory's speed) with small
# kernels in between (norms, conv, the delta rule, attention on one token) that hardly touch memory. While those run,
# memory sits idle. So right after a matvec starts, a second stream reads the next weights into L2 (the values are
# only summed into a dummy, so the loads stay), and the next matvec finds them there. Both streams are recorded in
# the same CUDA graph and joined at the end of the step. Reads only: the results cannot change.
@triton.jit
def l2_prefetch_kernel(a_ptr, na, b_ptr, nb, c_ptr, nc, sink_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for off in range(pid * BLOCK, na, step):
        o = off + tl.arange(0, BLOCK)
        acc += tl.load(a_ptr + o, mask=o < na, other=0, eviction_policy="evict_last")
    for off in range(pid * BLOCK, nb, step):
        o = off + tl.arange(0, BLOCK)
        acc += tl.load(b_ptr + o, mask=o < nb, other=0, eviction_policy="evict_last")
    for off in range(pid * BLOCK, nc, step):
        o = off + tl.arange(0, BLOCK)
        acc += tl.load(c_ptr + o, mask=o < nc, other=0, eviction_policy="evict_last")
    tl.store(sink_ptr + pid, tl.sum(acc, axis=0))


def l2_prefetch(stream, sink, parts):
    """Read up to 3 int32 views (pieces of weights) into L2 on `stream`, after what the current stream has queued."""
    parts = list(parts) + [parts[0][:0]] * (3 - len(parts))
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        l2_prefetch_kernel[(PF_PROGS,)](parts[0], parts[0].numel(), parts[1], parts[1].numel(), parts[2], parts[2].numel(),
                                   sink, BLOCK=4096, num_warps=4)


class Linear:
    """y = x W^T. Keeps W in fp16 (for matmuls) and in 8 bits (for a few vectors at a time, see point 5 at the top).
    8 bits: every 32 neighbouring weights share one scale = their biggest absolute value / 127, and each weight is stored
    as the nearest whole number of scales, -127..127. (The common per-group scheme, as in llama.cpp's Q8_0.)"""

    def __init__(self, W):
        R, C = W.shape
        self.W = W
        self.q = torch.empty(R, C, dtype=torch.int8, device=W.device)
        self.s = torch.empty(R, C // GROUP, dtype=torch.bfloat16, device=W.device)     # bf16: tiny scales don't underflow
        for i in range(0, R, 16384):                                                   # in pieces, to save memory
            w = W[i:i + 16384].float().view(-1, C // GROUP, GROUP)
            s = (w.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-30).to(torch.bfloat16)      # biggest weight -> +-127
            self.s[i:i + 16384] = s[..., 0]
            self.q[i:i + 16384] = (w / s.float()).round().clamp(-127, 127).to(torch.int8).view(-1, C)
        self.q32 = self.q.view(torch.int32).view(-1)            # the same bytes as int32 words (for l2_prefetch)
        self.s32 = self.s.view(torch.int32).view(-1)

    def __call__(self, x, partial=False, glu=False):
        """partial=True: the caller (add_rmsnorm) can take a split matmul's partial sums, [S, ..., R] fp32.
        glu=True: x is [..., 2C] = [gate | up] and the input is silu(gate) * up (fused into the matvec kernel)."""
        R, C = self.W.shape
        M = x.numel() // (2 * C if glu else C)                    # number of vectors
        if M == 1:
            y = torch.empty(*x.shape[:-1], R, device=x.device, dtype=FP16)
            int8_matvec_kernel[lambda meta: (triton.cdiv(R, meta["ROWS"]),)](x, self.q, self.s, y, R, C=C, STRIP=512,
                                                                              GROUP=GROUP, GLU=glu)
            return y
        if glu:      # 2+ vectors: a separate silu_mul is faster (in the matmul every program would redo it for its tile)
            x, glu = silu_mul(x), False
        if M <= SMALL_M and TENSOR_CORES and C % 256 == 0:
            # a few vectors (decode with batch <= 64): the time still goes into reading the weights, so read 8 bits
            BM = max(16, triton.next_power_of_2(M))               # tl.dot needs tiles of at least 16 rows
            split = C // 512 if partial and R <= 2048 else 1      # few rows: split the columns, see the kernel
            if split > 1:
                y = torch.empty(split, *x.shape[:-1], R, device=x.device, dtype=torch.float32)
            else:
                y = torch.empty(*x.shape[:-1], R, device=x.device, dtype=FP16)
            grid = lambda meta: (triton.cdiv(R, meta["BN"]), split)
            int8_matmul_kernel[grid](x.contiguous(), self.q, self.s, y, M, R, C=C, GROUP=GROUP, BM=BM, KS=C // split)
            return y
        return F.linear(x, self.W)


def add_rmsnorm(h, x, w, eps):
    """h [B,T,D] fp32 (updated in place if x is given), x [B,T,D] or [S,B,T,D] (partial sums) or None, w [D] fp32
    -> y [B,T,D] fp16."""
    N, D = h.shape[0] * h.shape[1], h.shape[2]
    y = torch.empty(h.shape, device=h.device, dtype=FP16)
    rows = 1 if N < 256 else 4
    S = x.shape[0] if x is not None and x.dim() == 4 else 1         # partial sums of a split matmul
    add_rmsnorm_kernel[(triton.cdiv(N, rows),)](h, y if x is None else x, w, y, N, eps,
                                                D=D, ROWS=rows, ADD=x is not None, S=S, num_warps=4)
    return y


def silu_mul(gu):
    """gu [B,T,2M] fp16 -> silu(first half) * second half, [B,T,M] fp16."""
    B, T, M2 = gu.shape
    N, M = B * T, M2 // 2
    y = torch.empty(B, T, M, device=gu.device, dtype=FP16)
    rows, cols = (1, 256) if N < 256 else (8, 512)
    silu_mul_kernel[(triton.cdiv(N, rows), triton.cdiv(M, cols))](gu, y, N, M=M, ROWS=rows, COLS=cols, num_warps=4)
    return y


class DecodeState:
    """Everything that lives between calls for one batch, at fixed addresses (that is what the graph records)."""

    def __init__(self, B, cap, d, dev):
        self.B, self.cap = B, cap
        self.ids = torch.zeros(B, dtype=torch.int64, device=dev)
        self.pos = torch.zeros(1, dtype=torch.int64, device=dev)            # position of the next token, on the GPU
        self.conv = {i: torch.empty(B, d.conv_dim, d.conv_k, device=dev, dtype=FP16) for i in d.gdn_layers}
        self.ssm = {i: torch.empty(B, d.lin_heads, d.lin_dk, d.lin_dv, device=dev, dtype=SSM_DTYPE) for i in d.gdn_layers}
        # replay buffer of the decode delta rule (point 9): u, k and g of the tokens since the last state write-back
        self.nbuf = torch.zeros(1, dtype=torch.int32, device=dev)                # tokens in it, on the GPU
        self.ru = {i: torch.zeros(B, d.lin_heads, REPLAY, d.lin_dv, device=dev, dtype=FP16) for i in d.gdn_layers}
        self.rk = {i: torch.zeros(B, d.lin_heads, REPLAY, d.lin_dk, device=dev, dtype=FP16) for i in d.gdn_layers}
        self.rg = {i: torch.zeros(B, d.lin_heads, REPLAY, device=dev, dtype=torch.float32) for i in d.gdn_layers}
        # int8 KV cache + one fp32 scale per (sequence, kv head, position). Zeros, not empty: never read past pos, and
        # zeros keep any padded lane finite.
        self.k = {i: torch.zeros(B, d.n_kv_heads, cap, d.head_dim, device=dev, dtype=torch.int8) for i in d.attn_layers}
        self.v = {i: torch.zeros_like(self.k[i]) for i in d.attn_layers}
        self.ks = {i: torch.zeros(B, d.n_kv_heads, cap, device=dev, dtype=torch.float32) for i in d.attn_layers}
        self.vs = {i: torch.zeros_like(self.ks[i]) for i in d.attn_layers}
        self.warm = False                # has one eager step run? (compiles and autotunes the Triton kernels)
        self.graph = self.logits = None


class FastBackbone:
    def __init__(self, weights, dims, slots):
        W, d = weights, dims             # our private dict: entries are popped so each bf16 tensor is freed once converted
        self.d, self.s = d, slots
        self.st = None

        def half(*names):
            return torch.cat([W.pop(n) for n in names]).to(FP16)

        def linear(*names):
            return Linear(half(*names))

        def full(name):
            return W.pop(name).float().contiguous()

        self.head = linear("embed_tokens.weight")                           # the LM head and the embedding table are one
        self.dev = self.head.W.device
        self.final_norm = full("norm.weight")
        self.layers = []
        for i, t in enumerate(d.layer_types):
            p = f"layers.{i}."
            L = dict(gdn=t == "linear_attention", in_norm=full(p + "input_layernorm.weight"),
                     post_norm=full(p + "post_attention_layernorm.weight"),
                     gate_up=linear(p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"),
                     down=linear(p + "mlp.down_proj.weight"))
            if L["gdn"]:
                q = p + "linear_attn."
                L.update(inp=linear(q + "in_proj_qkv.weight", q + "in_proj_z.weight", q + "in_proj_b.weight",
                                    q + "in_proj_a.weight"),
                         out=linear(q + "out_proj.weight"), conv_w=half(q + "conv1d.weight").squeeze(1).contiguous(),
                         A_log=full(q + "A_log"), dt_bias=full(q + "dt_bias"), norm_w=full(q + "norm.weight"))
            else:
                q = p + "self_attn."
                L.update(inp=linear(q + "q_proj.weight", q + "k_proj.weight", q + "v_proj.weight"),
                         out=linear(q + "o_proj.weight"),
                         q_norm=1.0 + full(q + "q_norm.weight"), k_norm=1.0 + full(q + "k_norm.weight"))
            self.layers.append(L)
        self.gdn_split = [d.conv_dim, d.lin_heads * d.lin_dv, d.lin_heads, d.lin_heads]
        self._pf_plan()
        self.inv_freq = 1.0 / (d.rope_theta ** (torch.arange(0, d.rotary_dim, 2, dtype=torch.float,
                                                             device=self.dev) / d.rotary_dim))

    def _pf_plan(self):
        """What each gap of a layer reads ahead (PF_MB): after `inp` the out projection and the start of gate_up,
        after `out` more of gate_up, after `down` the start of the next layer's inp (the head after the last layer)."""
        self.pf_stream = torch.cuda.Stream(device=self.dev)
        self.pf_sink = torch.zeros(SMS, dtype=torch.int32, device=self.dev)
        w = [int(mb * 2**20) // 4 for mb in PF_MB]                           # int32 words
        nxt = [L["inp"] for L in self.layers[1:]] + [self.head]
        for L, N in zip(self.layers, nxt):
            gu = L["gate_up"]
            L["pf"] = {"inp": (L["out"].q32, L["out"].s32, gu.q32[:w[0]]),
                       "out": (gu.q32[w[0]:w[0] + w[1]], gu.s32),
                       "down": (N.q32[:w[2]],)}

    def _pf(self, L, where, decode, B):
        if decode and B < PREFETCH_MAX_B and where in PF_WHERE:
            l2_prefetch(self.pf_stream, self.pf_sink, L["pf"][where])

    # ------------------------------------------------------------ the model (shared by prefill and decode)
    def _forward(self, ids, st, rows, decode):
        """ids [b, T] = the sequences `rows` (a slice of the batch) -> logits [b, vocab] of the last position."""
        d = self.d
        T = ids.shape[1]
        h = F.embedding(ids, self.head.W).float()                            # the fp32 residual stream
        x = None                                                            # output of the previous block, not yet added
        for i, L in enumerate(self.layers):
            y = add_rmsnorm(h, x, L["in_norm"], d.eps)
            x = (self._gdn if L["gdn"] else self._attn)(i, L, y, st, rows, decode)
            self._pf(L, "out", decode, ids.shape[0])
            y = add_rmsnorm(h, x, L["post_norm"], d.eps)
            x = L["down"](L["gate_up"](y), partial=True, glu=True)          # silu(gate) * up happens in there
            self._pf(L, "down", decode, ids.shape[0])
        if T > 1:
            h, x = h[:, -1:].contiguous(), x[..., -1:, :].contiguous()      # only the last position needs logits
        logits = self.head(add_rmsnorm(h, x, self.final_norm, d.eps)[:, 0])
        if decode and ids.shape[0] < PREFETCH_MAX_B:
            torch.cuda.current_stream().wait_stream(self.pf_stream)          # join the read-ahead stream
        return logits

    def _gdn(self, i, L, x, st, rows, decode):
        d, s = self.d, self.s
        B, T, _ = x.shape
        # qkv, z, b, a are column slices (views) of one matmul output: the kernels read them in place, no copies
        qkv, z, b, a = L["inp"](x).split(self.gdn_split, dim=-1)
        self._pf(L, "inp", decode, B)
        if decode:
            qkv = s.conv1d_decode(qkv[:, 0], st.conv[i], L["conv_w"])
            if B >= REPLAY_MIN_B:     # big batch: the state's traffic matters, write it back only every REPLAY steps
                o = gdn_replay(qkv, a[:, 0], b[:, 0], L["A_log"], L["dt_bias"], st.ssm[i], st.ru[i], st.rk[i],
                               st.rg[i], st.nbuf)
            else:                     # small batch: the plain kernel, state read and written every step
                o = s.gdn_decode(qkv, a[:, 0], b[:, 0], L["A_log"], L["dt_bias"], st.ssm[i])
        else:
            # the final conv and delta-rule states are written straight into the decode buffers
            qkv, _ = s.conv1d_prefill(qkv, L["conv_w"], state=st.conv[i][rows])
            o, _ = s.gdn_prefill(qkv, a, b, L["A_log"], L["dt_bias"], state=st.ssm[i][rows])
        y = s.gated_rmsnorm(o.reshape(-1, d.lin_dv), z, L["norm_w"], d.eps)    # z: [B, T, H*D] slice, read in place
        return L["out"](y.view(B, T, -1), partial=True)

    def _attn(self, i, L, x, st, rows, decode):
        d = self.d
        B, T, _ = x.shape
        nh, kh, hd = d.n_heads, d.n_kv_heads, d.head_dim
        p = L["inp"](x)                                                     # [B, T, q|gate per head, k, v]
        self._pf(L, "inp", decode, B)
        K, V, Ks, Vs = st.k[i], st.v[i], st.ks[i], st.vs[i]
        r0 = 0 if decode else rows.start                                    # this slice's first sequence in the cache
        q = torch.empty(B, nh, T, hd, device=x.device, dtype=FP16)
        if decode:
            k = v = q                                                       # (not used in decode)
        else:                                                               # this prefill's own k, v, unrounded
            k = torch.empty(B, kh, T, hd, device=x.device, dtype=FP16)
            v = torch.empty_like(k)
        # q/k norm + RoPE; q -> q, k and v -> the int8 cache (at position st.pos in decode, 0..T-1 in prefill)
        attn_prep_kernel[(B * T, nh + 2 * kh)](p, L["q_norm"], L["k_norm"], self.inv_freq, st.pos, q, K, V, Ks, Vs,
                                               k, v, T, r0, st.cap, p.shape[-1], d.eps, NH=nh, KH=kh, HD=hd,
                                               RD=d.rotary_dim, DECODE=decode, num_warps=2)
        if decode:
            o = attn_decode(q, K, V, Ks, Vs, st.pos, hd ** -0.5)                                            # [B,nh,1,hd]
        else:
            if TENSOR_CORES:   # sm_80+: flash attention shares each k/v head between its g query heads itself
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=hd ** -0.5, enable_gqa=True)
            else:              # T4: enable_gqa would mean SDPA's slow "math" path, so repeat k/v per query head here
                g = nh // kh
                k, v = (t[:, :, None].expand(B, kh, g, T, hd).reshape(B, nh, T, hd) for t in (k, v))
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=hd ** -0.5)
        y = torch.empty(B, T, nh * hd, device=x.device, dtype=FP16)
        attn_gate_kernel[(B * T, nh)](o.contiguous(), p, y, T, p.shape[-1], NH=nh, HD=hd, num_warps=2)
        return L["out"](y, partial=True)

    # ------------------------------------------------------------ interface
    @torch.no_grad()
    def prefill(self, input_ids, max_len):
        B, T = input_ids.shape
        cap = triton.cdiv(max(max_len, T), CAP_STEP) * CAP_STEP
        if self.st is None or (self.st.B, self.st.cap) != (B, cap):
            self.st = None                                                  # free the old buffers (and graph) first
            self.st = DecodeState(B, cap, self.d, self.dev)
        st = self.st
        st.pos.fill_(T)
        st.nbuf.zero_()                                                     # the prefill state is the checkpoint
        n = max(1, PREFILL_TOKENS // T)                                     # sequences per slice
        out = [self._forward(input_ids[i:i + n], st, slice(i, min(i + n, B)), False) for i in range(0, B, n)]
        return out[0] if len(out) == 1 else torch.cat(out)

    @torch.no_grad()
    def decode(self, input_ids):
        st = self.st
        st.ids.copy_(input_ids)
        # A: first call -> run normally, because Triton's autotuner can't work while a graph is being recorded
        if not st.warm:
            st.warm = True
            return self._step(st)
        # B: second call -> record one decode step (this only writes the steps down, nothing runs yet)
        if st.graph is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                st.logits = self._step(st)
            st.graph = graph
        # C: every call from the second on -> play the recording (it reads the new token from st.ids)
        st.graph.replay()
        return st.logits.clone()                # a copy: the next replay writes into the same memory again

    def _step(self, st):
        logits = self._forward(st.ids[:, None], st, slice(None), True)
        st.pos.add_(1)
        st.nbuf.add_(1).remainder_(REPLAY)                                  # every layer appended (or wrote back)
        return logits
