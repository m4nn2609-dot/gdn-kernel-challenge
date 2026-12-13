import pathlib, re
p = pathlib.Path("kernel_lab/solution.py"); s = p.read_text(encoding="utf-8").replace("\r\n", "\n")
def r(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:120]); s = s.replace(a, b)

# ---- header
head = s[:s.index("# One program = one [BLOCK_T time steps")]
r(head, '''"""Part 1: the five kernels, written in Triton.

Each function has the name and signature the evaluator expects (GDN_Kernel_Challenge.pdf, section 3), allocates its
outputs, and launches one or more Triton kernels on the current CUDA stream. Inputs are never modified, except the
state tensors that the spec marks "update in place". All maths is done in fp32; outputs are rounded to the input dtype.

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
def _bucket(n):
    """ceil(log4(n)): 1 -> 0, 2..4 -> 1, 5..16 -> 2, 17..64 -> 3, 65..256 -> 4, ..."""
    return ((n - 1).bit_length() + 1) // 2


''')

# ---- conv1d_prefill
r('''    key=["B", "T"],
)
@triton.jit
def conv1d_prefill_kernel(x_ptr, w_ptr, y_ptr, state_ptr, B, T, C,
                          K: tl.constexpr,''', '''    key=["size_bucket"],
)
@triton.jit(do_not_specialize=["T", "size_bucket"])
def conv1d_prefill_kernel(x_ptr, w_ptr, y_ptr, state_ptr, T, size_bucket,
                          C: tl.constexpr, K: tl.constexpr,''')
r('''    t = pt * BLOCK_T + tl.arange(0, BLOCK_T)                 # [BLOCK_T] my time steps
''', '''    t0 = pt * BLOCK_T                                        # my first time step
    r = tl.arange(0, BLOCK_T)                                # [BLOCK_T] row inside my tile
    t = t0 + r                                               # [BLOCK_T] my time steps
''')
r('''    xb = x_ptr + b.to(tl.int64) * T * C                      # start of sequence b (int64: B*T*C can be ~1.6e9)
''', '''    xb = x_ptr + b.to(tl.int64) * T * C                      # start of sequence b (int64: these offsets can pass 2^31)
    tile = r[:, None] * C + c[None, :]                       # offsets inside the tile: small, so int32 is enough
''')
r('''        tt = t - (K - 1) + j                                 # time step that tap j reads
''', '''        back = K - 1 - j                                     # tap j reads `back` steps into the past
        tt = t - back
''')
r('''xv = tl.load(xb + tt[:, None] * C + c[None, :], mask=m, other=0.0)   # other=0''', '''xv = tl.load(xb + (t0 - back).to(tl.int64) * C + tile, mask=m, other=0.0)   # other=0''')
r('''    tl.store(y_ptr + b.to(tl.int64) * T * C + t[:, None] * C + c[None, :], y.to''', '''    tl.store(y_ptr + (b.to(tl.int64) * T + t0) * C + tile, y.to''')
r('''        sv = tl.load(xb + ts[None, :] * C + c[:, None], mask''', '''        sv = tl.load(xb + ts[None, :].to(tl.int64) * C + c[:, None], mask''')
r('''        tl.store(state_ptr + b * C * K +''', '''        tl.store(state_ptr + b.to(tl.int64) * C * K +''')
r("conv1d_prefill_kernel[grid](x, weight, y, state, B, T, C, K=K)", "conv1d_prefill_kernel[grid](x, weight, y, state, T, _bucket(B * T), C=C, K=K)")

# ---- conv1d_decode
r('''# Autotune tries every (BLOCK, num_warps) once per new batch size B and keeps the fastest.
# restore_value''', '''# One program = BLOCK channels of one sequence. The shifted window and the new input are read once, used for the output,
# and written back as the new state.
# restore_value''')
r('''    key=["B"],
    restore_value=["state_ptr"],
)
@triton.jit
def conv1d_decode_kernel(x_ptr,state_ptr,w_ptr,y_ptr,B,C,BLOCK:tl.constexpr,K:tl.constexpr):
    b=tl.program_id(0)
''', '''    key=["size_bucket"],
    restore_value=["state_ptr"],
)
@triton.jit(do_not_specialize=["size_bucket"])
def conv1d_decode_kernel(x_ptr,state_ptr,w_ptr,y_ptr,size_bucket,C:tl.constexpr,BLOCK:tl.constexpr,K:tl.constexpr):
    b=tl.program_id(0).to(tl.int64)
''')
r("    tl.store(y_ptr+b*C+c,y.to(y_ptr.dtype.element_ty),mask=c<C)\n\n\n\n\n\n", "    tl.store(y_ptr+b*C+c,y.to(y_ptr.dtype.element_ty),mask=c<C)\n\n\n")
r("conv1d_decode_kernel[grid](x,conv_state,weight,y,B,C,K=K)", "conv1d_decode_kernel[grid](x,conv_state,weight,y,_bucket(B),C=C,K=K)")

# ---- gdn_prefill comments
a = s.index("# Three kernels (v3)."); b = s.index("@triton.jit\ndef _gdn_gates")
s = s[:a] + '''# Three kernels; each chunk of BT=32 tokens is handled as two halves of HB=16 rows:
# Kernel 1 (inv, one program per chunk, all in parallel): row stats (q/k norms, beta, gc), attn, and Tinv = (I + A)^-1
#   by BLOCKED inversion: the two 16x16 diagonal blocks by forward substitution, the off-diagonal block with two small
#   matmuls, T21 = -T22 A21 T11. Only 16x16 tiles are alive, so they fit in registers, and the sequential loop is short.
#   (Standard formula for a block-triangular inverse; FLA inverts its chunks with the same blocking.)
# Kernel 2 (prep, one program per chunk and BD columns, no loop): w, u, qd, kd from Tinv and the row stats.
# Kernel 3 (scan, one program per (sequence, head, BV value columns)): walks the chunks in order and only does the
#   matmuls that need S. S stays in fp32 registers. (Same split as FLA's chunk_delta_h: one kernel that loops over
#   chunks and owns a slice of the state's columns, because the columns never interact.)
# Scratch buffers use the INPUT's 16-bit type. bf16 inputs can be as large as 1e38, fp16 stops at 65504: storing bf16
# data in fp16 would overflow to inf for large (but valid) inputs.
# Note: Triton only uses tensor cores from Ampere (sm_80) on. On a T4 (sm_75) tl.dot runs as ordinary fp32 multiply-adds.

''' + s[b:]
r('''    ab = (seq * T + t) * H + h
''', '''    ab = (seq.to(tl.int64) * T + t0) * H + h + tl.arange(0, HB) * H
''')
r('''num_stages=1) for w in (1, 2, 4)], key=["B", "T"])
@triton.jit
def gdn_prefill_inv''', '''num_stages=1) for w in (1, 2, 4)], key=["size_bucket"])
@triton.jit(do_not_specialize=["T", "n_chunks", "size_bucket"])
def gdn_prefill_inv''')
r('''                           B, T, n_chunks, scale,
''', '''                           T, n_chunks, size_bucket, scale,
''')
r("(configs=[" if False else '''for bd in (32, 64) for w in (2, 4)],
    key=["B", "T"],
)
@triton.jit
''', '''for bd in (32, 64) for w in (2, 4)],
    key=["size_bucket"],
)
@triton.jit(do_not_specialize=["T", "n_chunks", "size_bucket"])
''')
r("w_ptr, u_ptr, qd_ptr, kd_ptr, B, T, n_chunks,\n", "w_ptr, u_ptr, qd_ptr, kd_ptr, T, n_chunks, size_bucket,\n")
r('''    configs=[triton.Config({"BV": bv}, num_warps=w, num_stages=s)
             for bv in (16, 32, 64) for w in (2, 4, 8) for s in (1, 2)],
    key=["B", "T"],
)
@triton.jit
''', '''    configs=[triton.Config({"BV": bv}, num_warps=w, num_stages=1) for bv in (16, 32, 64) for w in (2, 4, 8)],
    key=["batch_bucket", "len_bucket"],   # two buckets: B decides how many programs run at once, T how long each one is
)
@triton.jit(do_not_specialize=["T", "n_chunks", "batch_bucket", "len_bucket"])
''')
r('''                            B, T, n_chunks,
                            H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV''', '''                            T, n_chunks, batch_bucket, len_bucket,
                            H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV''')
r('''beta, gc, cd,
                                              B, T, n_chunks, scale, H''', '''beta, gc, cd,
                                              T, n_chunks, _bucket(B * T), scale, H''')
r("gc, w, u, qd, kd, B, T, n_chunks,\n", "gc, w, u, qd, kd, T, n_chunks, _bucket(B * T),\n")
r("attn, cd, o, state, B, T, n_chunks, H=H, D=D, BT=BT)", "attn, cd, o, state, T, n_chunks, _bucket(B), _bucket(T),\n                                  H=H, D=D, BT=BT)")
r("# chunk size: the chunked form is exact for any size; 32 keeps every tile within the T4's 64 KB smem", "# chunk size: the chunked form is exact for any size; 32 keeps every tile within a T4's 64 KB of shared memory")

# ---- gdn_decode
r('''             for w in (1, 2, 4, 8)],              # 1 warp + BV=8 = FLA's fused_recurrent choice
    key=["B"],''', '''             for w in (1, 2, 4, 8)],              # 1 warp + BV=8 = FLA's fused_recurrent choice
    key=["size_bucket"],''')
r('''@triton.jit
def gdn_decode_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, state_ptr, o_ptr, B, scale,''', '''@triton.jit(do_not_specialize=["size_bucket"])
def gdn_decode_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, state_ptr, o_ptr, size_bucket, scale,''')
r("    row = qkv_ptr + seq * 3 * H * D\n", "    row = qkv_ptr + seq.to(tl.int64) * 3 * H * D\n")
r("    tl.store(o_ptr + bh * D + vv, o.to", "    tl.store(o_ptr + bh.to(tl.int64) * D + vv, o.to")
r("    # v6: both reductions read", "    # both reductions read")
r("dt_bias, state, o, B, D ** -0.5, H=H, D=D)\n    return o\n", "dt_bias, state, o, _bucket(B), D ** -0.5, H=H, D=D)\n    return o\n\n")

# ---- gated_rmsnorm
r("# Autotune: Triton tries each config below the first time it sees a new N, times them, and keeps the fastest.\n# ROWS =", "# One program = ROWS whole rows: one mean per row, then everything elementwise in the same pass.\n# ROWS =")
r('''    key=["N"],
)
@triton.jit
def my_kernel(x_ptr,z_ptr,y_ptr,w_ptr,eps,N,D''', '''    key=["size_bucket"],
)
@triton.jit(do_not_specialize=["N","size_bucket"])
def my_kernel(x_ptr,z_ptr,y_ptr,w_ptr,eps,N,size_bucket,D''')
r('''    rows=pid*ROWS+tl.arange(0,ROWS)             # [ROWS]  which rows this program owns
''', '''    r0=tl.arange(0,ROWS)                        # [ROWS]  row number inside the tile
    rows=pid*ROWS+r0                            # [ROWS]  which rows this program owns
''')
r('''    offs=rows[:,None]*D+cols[None,:]            # [ROWS, D] memory position of every element
''', '''    offs=pid.to(tl.int64)*ROWS*D+(r0[:,None]*D+cols[None,:])   # [ROWS, D] memory position of every element (int64)
''')
r("weight,eps,N,D=D)", "weight,eps,N,_bucket(N),D=D)")
p.write_text(s, encoding="utf-8", newline="\n")
