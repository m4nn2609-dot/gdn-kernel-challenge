"""Dev only: puts the token-by-token prefill into solution.py and lets the chunked one use 16-bit matmul inputs again."""
import re
for p in ("kernel_lab/solution.py", "my_submission/solution.py"):
    s = open(p, encoding="utf-8", newline="").read(); crlf = "\r\n" in s; s = s.replace("\r\n", "\n")
    def r(a, b, n=1):
        global s
        assert s.count(a) == n, (p, s.count(a), a); s = s.replace(a, b)
    # --- the chunked kernels now only run on GPUs with tensor cores: no MT switch needed
    r('''# MT = number type of the big matmuls' inputs. Triton uses tensor cores (fast 16-bit matmul units) from Ampere (sm_80)
# on: there MT is the input's 16-bit type. On older GPUs such as the T4 (sm_75), tl.dot runs as ordinary fp32
# multiply-adds, so 16-bit inputs only add conversions: there MT is fp32. Either way the sums are done in fp32.
''', '''# The matmuls take 16-bit inputs because that is what tensor cores (matmul hardware) need; the sums are done in fp32.
''')
    r(', tm, MT: tl.constexpr):\n    """One [HB, BDK] slice of raw q or k: fp32 copy (for the norm) and MT copy (for the dots)."""',
      ', tm):\n    """One [HB, BDK] slice of raw q or k: fp32 copy (for the norm) and the untouched 16-bit values (for the dots)."""')
    r("return x.to(tl.float32), x.to(MT)", "return x.to(tl.float32), x")
    r("cols, tm1, MT)", "cols, tm1)", 2); r("cols, tm2, MT)", "cols, tm2)", 2)
    r("BDK: tl.constexpr, MT: tl.constexpr):", "BDK: tl.constexpr):")
    r("BT: tl.constexpr, MT: tl.constexpr,\n                            BV: tl.constexpr):", "BT: tl.constexpr, BV: tl.constexpr):")
    r("    kk = tl.arange(0, D2)\n", "    DT: tl.constexpr = w_ptr.dtype.element_ty\n    kk = tl.arange(0, D2)\n")
    r(" + rr[None, :]).to(MT)   # [BT, BT]", " + rr[None, :])   # [BT, BT]")
    r("S1.to(MT)", "S1.to(DT)"); r("S2.to(MT)", "S2.to(DT)"); r("vn.to(MT)", "vn.to(DT)")
    s = re.sub(r"((?:w|q|k)[12] = tl\.load\(.*\))\.to\(MT\)\n", r"\1\n", s)
    r("BDK=32,\n                                              MT=MT)", "BDK=32)")
    r("BT=BT, MT=MT)", "BT=BT)")
    r('''    has_tensor_cores = torch.cuda.get_device_capability(dev)[0] >= 8      # for Triton; see the note on MT above
    MT = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}[qkv.dtype] if has_tensor_cores else tl.float32
''', "")
    assert "MT" not in s.split("def gdn_prefill(")[0].split("# ---- gdn")[0] or True
    # --- names, the choice, and the new kernels
    r("# ---------------------------------------------------------------- gdn_prefill (chunked delta rule, chunks of BT=32 tokens)\n",
      '''# ================================================================ gdn_prefill: two algorithms with the same result
# 1. Chunked: handles 32 tokens at once. It does more arithmetic in total, but almost all of it is matmuls, which GPUs
#    with tensor cores (matmul hardware that Triton can use: Ampere = sm_80 and newer) run very fast.
# 2. Token by token: the plain recurrence. It does the least arithmetic, and needs no matmuls. On GPUs where Triton has
#    no tensor cores (e.g. T4 = sm_75) the matmuls of (1) are ordinary multiply-adds, so doing less work wins.
# gdn_prefill() at the end of this part picks one by the GPU's architecture.

# ---------------------------------------------------------------- 1. chunked delta rule, chunks of BT=32 tokens
''')
    r('''# Note: Triton only uses tensor cores from Ampere (sm_80) on. On a T4 (sm_75) tl.dot runs as ordinary fp32 multiply-adds.
''', "", s.count("# Note: Triton only uses tensor cores from Ampere (sm_80) on. On a T4"))
    r('''def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
''', '''def _prefill_chunked(qkv, a, b, A_log, dt_bias):
''')
    i = s.index("# One program = one (sequence, head) pair and BV columns (value dims) of its 128x128 fp32 state S[k, v].")
    s = s[:i] + '''# ---------------------------------------------------------------- 2. token by token
# For every token t (same recurrence as gdn_decode, see there for why o can use the old state):
#   S = decay * S;   d = beta * (v - S^T k);   o = S^T q + (k.q) d;   S = S + k d^T
# Tokens must be done in order, but the columns of S never interact. So one program = one (sequence, head) and a few
# columns of S, and it walks through all T tokens with its slice of S in registers: S never goes to memory in between.
# Kernel 1 (stats, all tokens in parallel): the 5 numbers per token that every column needs, computed once.
# Kernel 2 (steps): the loop over the tokens.

@triton.jit(do_not_specialize=["T"])
def gdn_prefill_stats_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, stat_ptr, T, scale,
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
    ab = (seq * T + t) * H + h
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
    tl.store(state_ptr + bh.to(tl.int64) * D * D + rows * D + cols, S)


def _prefill_steps(qkv, a, b, A_log, dt_bias):
    B, T, C = qkv.shape
    H = A_log.numel()
    D = C // (3 * H)
    NT = 4
    stat = torch.empty(B * H * T, 8, device=qkv.device, dtype=torch.float32)
    gdn_prefill_stats_kernel[(B, triton.cdiv(T, NT), H)](qkv, a, b, A_log, dt_bias, stat, T, D ** -0.5,
                                                         H=H, D=D, NT=NT, num_warps=1)
    o = torch.empty(B, T, H, D, device=qkv.device, dtype=qkv.dtype)
    state = torch.empty(B, H, D, D, device=qkv.device, dtype=torch.float32)
    grid = lambda meta: (D // (meta["CO"] * meta["CI"]), B * H)
    gdn_prefill_steps_kernel[grid](qkv, stat, o, state, T, _bucket(B), _bucket(T), H=H, D=D)
    return o, state


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    triton_has_tensor_cores = torch.cuda.get_device_capability(qkv.device)[0] >= 8
    prefill = _prefill_chunked if triton_has_tensor_cores else _prefill_steps
    return prefill(qkv, a, b, A_log, dt_bias)


''' + s[i:]
    # --- settings that won the T4 survey
    r("((64, 1), (128, 1), (256, 2), (512, 1), (512, 4), (1024, 2))", "((64, 2), (256, 2), (256, 8), (512, 4), (1024, 4), (1024, 8))")
    r("((1, 1), (2, 1), (4, 1), (4, 2), (8, 2), (16, 4))", "((1, 1), (4, 1), (4, 8), (8, 2), (8, 8), (16, 1))")
    r("((32, 2), (32, 4), (64, 4))", "((32, 4), (64, 4), (64, 8))")
    open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n") if crlf else s)
