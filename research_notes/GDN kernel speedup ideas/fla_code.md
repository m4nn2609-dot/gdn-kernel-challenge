# FLA (flash-linear-attention) gated delta rule: kernel structure for prefill and decode

Source snapshot: `fla-org/flash-linear-attention` main, commit `3fb9a1aa17aeb31c1d88343f62354af357c40e35` (committed 2026-12-11), shallow-cloned and read directly. Every link below is pinned to that commit, so line numbers stay valid. Short form used below: `B/` = `https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/`.

Note: the layout has changed since older FLA versions. The GDN forward is now in `fla/ops/gated_delta_rule/chunk_fwd.py` and `chunk_fwd_intra.py`, not in `chunk.py` with separate `chunk_scaled_dot_kkt` / `solve_tril` / `wy_fast` calls. The older 3-kernel path (kkt, then solve_tril, then wy) is still there, but only as a fallback for BT=16 and Intel GPUs.

## Q1. Exact kernel sequence of `chunk_gated_delta_rule_fwd` (names, grids, outputs, dtypes)

### Takeaway
At BT=64 on NVIDIA, the forward runs 5 Triton launches: (optional l2norm q, l2norm k, optional beta-sigmoid), then gate-cumsum, then intra_sub_chunk, then inter_solve (merges the solve and computes w and u), then fwd_h (state scan, which also emits v_new), then fwd_o. Everything stored between kernels is bf16 (input dtype). The exceptions are g (fp32, already in log2 units), the per-32-row diagonal inverse `Ai` (fp32), and the final state (fp32). FLA never stores q·kT, a decayed k ("kd") or a decayed q ("qd").

### Cited Findings
- Top-level forward (`chunk_gated_delta_rule_fwd`): `g = chunk_gate_cumsum_fwd(g, ..., scale=RCP_LN2)`, then `w, u, A = chunk_gated_delta_rule_fwd_intra(k, v, g, beta)`, then `h, v_new, final_state = chunk_gated_delta_rule_fwd_h(k, w, u, g, ...)`, then `o = chunk_fwd_o(q, k, v=v_new, h, g, scale)`. The default is `chunk_size=64`. — [chunk_fwd.py L18-109](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/chunk_fwd.py)
- l2norm and beta-sigmoid happen in the autograd wrapper, before the chunk forward. They are separate kernels, not fused into the chunk kernels: `if use_qk_l2norm_in_kernel: q, q_rstd = l2norm_fwd(q); k, k_rstd = l2norm_fwd(k)` and `beta = fused_beta_sigmoid(...)` if requested. — [chunk.py L55-61](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/chunk.py)
- `chunk_gated_delta_rule_fwd_intra` (BT in {32, 64}, non-Intel) uses BC=16.
  - Launch 1: `chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk[(B*HV*NC*NT,)]` with `NC = BT//(2*BC)` (=2 for BT=64). Each program solves one 32x32 diagonal sub-block.
  - Launch 2 (only if BT > 32): `chunk_gated_delta_rule_fwd_kernel_inter_solve[(B*HV*NT,)]`. It merges the solve and writes w and u.
  - Allocations: `A = torch.empty(B,T,HV,BT, dtype=k.dtype)`, `Ai = torch.empty(B,T,HV,2*BC, dtype=torch.float32)`, `w = k.new_empty(B,T,HV,K)`, `u = torch.empty_like(v)`.
  - For BT=32 the single sub_chunk launch finishes the solve, then `chunk_gated_delta_rule_fwd_wy` computes w and u.
  - For BT=16 or Intel the fallback is `chunk_scaled_dot_kkt_fwd` (fp32 output), then `solve_tril` (output k.dtype), then `chunk_gated_delta_rule_fwd_wy`.
  - [chunk_fwd_intra.py L443-569](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/chunk_fwd_intra.py)
- State scan output: `h = k.new_empty(B, NT, HV, K, V)` (k.dtype, i.e. bf16), `final_state = k.new_zeros(N, HV, K, V, dtype=torch.float32)`, `v_new = torch.empty_like(u)` (bf16). Grid is `(cdiv(V, BV) * N * HV,)`. — [chunk_delta_h.py L649-710](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_delta_h.py)
- Output: `o = torch.empty_like(v)`. Grid is `(cdiv(V,BV)*NT, B*HV)`. — [chunk_o.py L552-598](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_o.py)
- The gate cumsum is stored as fp32 (`output_dtype=torch.float` default in `chunk_gate_cumsum_fwd`). — [common/gate.py ~L495-545](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/gate.py)

### Inferences
- Rough mapping onto our pipeline:
  - FLA {intra_sub_chunk + inter_solve} ≈ our {inv + prep}.
  - FLA fwd_h ≈ our scan.
  - FLA fwd_o ≈ our out.
- FLA saves HBM traffic in three ways:
  - It never materialises qd/kd. Gating is applied in registers from g.
  - It never stores q·kT. fwd_o recomputes it.
  - It stores w/u/A/h/v_new in bf16 rather than fp32.
- The extra launches FLA has (gate cumsum, l2norm) are cheap elementwise kernels. Our fusion of l2norm and cumsum into the inv kernel is a legitimate improvement over FLA, not a regression.

### Gaps
- I did not benchmark FLA on a T4. The launch count is from code reading, not profiling.

## Q2. Chunk size and how the lower-triangular `(I + A)^-1` is solved (block sizes, merge strategy, tl.dot use, 16x16 base case)

### Takeaway
BT=64, split into four 16x16 diagonal blocks.

1. Each 16x16 block is inverted by either a 14-step forward-substitution loop (on GPUs without TF32, including T4) or recursive doubling with `tl.dot` (on Ampere+ with Triton ≥3.6).
2. Pairs of blocks are merged into 32x32 inverses in the same program: `Ai10 = -Ai11 @ (A10 @ Ai00)`, done with `tl.dot`.
3. A second kernel merges the two 32x32 inverses into the 64x64 inverse (`Ai20 = -(Ai23 @ A20) @ Ai01`) and immediately computes w and u without re-reading A.

### Cited Findings
- `chunk_size not in (16, 32, 64)` raises. The default is 64. — [chunk_fwd_intra.py L483-484](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/chunk_fwd_intra.py)
- Precision and method selection (module level):
  - If Triton ≥3.6 and TF32 is supported: diag precision `tf32x3`, dot precision `bf16x3`.
  - Otherwise: diag precision `'ieee'` and dot precision `'tf32' if IS_TF32_SUPPORTED else 'ieee'`.
  - `USE_RECURSIVE_DOUBLING = SOLVE_TRIL_DIAG_PRECISION != 'ieee'`.
  - `IS_TF32_SUPPORTED = (IS_NVIDIA and capability[0] >= 8)`.
  - So on T4 (sm_75), FLA uses forward substitution and IEEE fp32 dots for the merges.
  - Sources: [chunk_fwd_intra.py L34-49](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/chunk_fwd_intra.py); [utils/hardware.py L116](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/utils/hardware.py)
- `intra_sub_chunk` kernel (one program per (b, hv, 32-row sub-chunk, chunk)):
  - Loops over K in BK slices and accumulates three 16x16 fp32 tiles with `tl.dot`: `b_A00 = dot(k0, k0^T)`, `b_A11 = dot(k1, k1^T)`, `b_A10 = dot(k1, k0^T)`.
  - Then applies the masked decay: `b_A00 *= where(strict_lower & valid, exp2(g0[:,None]-g0[None,:]), 0)`.
  - Then `b_Ai00 = -b_A00 * beta0[:,None]`, and inverts with `forward_substitution_16x16(None, b_Ai00, ...) + I` (or `recursive_doubling_16x16`).
  - For the second block: `b_A10 = b_A10 * beta1[:,None]`, then `b_A10 = tl.dot(b_A10, b_Ai00)`. The comment says: "absorb b_Ai00 before inverting b_Ai11 so the two 16x16 inverses do not overlap in registers". Then invert Ai11, then `b_Ai10 = -tl.dot(b_Ai11, b_A10)`.
  - Stores the 32x32 block into `A` (k.dtype) and an fp32 copy into `Ai`. Zeroes the upper-right blocks.
  - Autotune: `BK in [32, 64]`, `num_warps=1`, `num_stages in [2, 3]`.
  - [chunk_fwd_intra.py L66-221](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/chunk_fwd_intra.py)
- `inter_solve` kernel (one program per (b, hv, chunk)):
  - Loads the fp32 diagonal inverses `Ai01` (rows 0-31) and `Ai23` (rows 32-63).
  - Computes `b_A20 = dot(k23, k01^T)`, scaled by `exp2(g23[:,None]-g01[None,:]) * beta23[:,None]`.
  - Then `b_A20 = tl.dot(b_Ai23, b_A20)` and `b_Ai20 = -tl.dot(b_A20, b_Ai01)`, using `input_precision=SOLVE_TRIL_DOT_PRECISION`.
  - Casts `Ai01`, `Ai23`, `Ai20` to `k.dtype` (bf16).
  - Then `w01 = dot(A01, k01*beta01*exp2(g01))` and `w23 = dot(A23, kb23, dot(A20, kb01))`, and the same pattern for `u` with `v*beta` using `allow_tf32=False`.
  - Docstring: "Using the block structure ... directly in registers avoids re-reading A from HBM and skips multiplying the zero upper-right quadrant."
  - Autotune: `(BK,BV) in [(32,32),(64,64)]` on GPUs below Ampere-class smem (T4). Otherwise `[(64,64),(128,64),(64,128)]`. `num_warps in [2,4]`, `num_stages in [1,2,3]` (stage 1 only for 64/64 w2).
  - [chunk_fwd_intra.py L51, L223-440](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/chunk_fwd_intra.py)
- `forward_substitution_16x16` base case (this is the T4 path):

  ```
  o_i = tl.arange(0, 16)
  for i in range(BLOCK_OFFSET + 2, min(BLOCK_OFFSET + 16, T - row_base)):
      b_a = tl.sum(tl.where((o_i == i - BLOCK_OFFSET)[:, None], b_A, 0.), 0)   # extract row i
      b_a += tl.sum(b_a[:, None] * b_A, 0)                                     # a <- a @ (I + L)
      b_A = tl.where((o_i == i - BLOCK_OFFSET)[:, None], b_a, b_A)            # write row back
  return b_A   # caller adds I
  ```

  - Rows 0 and 1 are already exact, so the loop starts at i=2. That is 14 iterations, not 15.
  - The loop is bounded by `T - row_base`, so tail rows are skipped.
  - b_A holds `L = M - I` (zero diagonal), initialised to `-beta*A`.
  - [solve_tril.py L33-76](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/utils/solve_tril.py)
- `recursive_doubling_16x16` (Ampere+): `M_1 = I + N_0` (2x2 blocks), then `M_{k+1} = M_k + (M_k @ N_k) @ M_k` for 4x4, 8x8 and 16x16, using masks built from bit shifts of the row and column indices. That is 6 `tl.dot` calls on 16x16 tiles and no sequential loop. — [solve_tril.py L79-130](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/utils/solve_tril.py)
- Standalone `solve_tril` 64x64 merge (fallback path):
  - `Ai21 = -(Ai22 @ A21) @ Ai11`
  - `Ai31 = -Ai33 @ (A31 @ Ai11 + A32 @ Ai21)`
  - `Ai41 = -Ai44 @ (A41 @ Ai11 + A42 @ Ai21 + A43 @ Ai31)`
  - Stores with `fp_downcast_rounding="rtne"`.
  - Autotune: `num_warps in [1,2,4,8]`, `num_stages in [2..5]`.
  - [solve_tril.py L305-470](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/utils/solve_tril.py)

### Inferences
- Our design (BT=32 = two 16x16 halves, forward substitution, then `T21 = -T22 A21 T11`) is essentially FLA's `intra_sub_chunk` at BT=32. Two small differences: FLA starts the loop at row 2 rather than 1, and FLA folds Ai00 into A10 before inverting block 11 to reduce register pressure. Both are cheap to copy.
- The main structural difference is that FLA fuses the w/u computation into the final merge kernel (inter_solve). That avoids writing the full inverse and re-reading it.
- At BT=64, FLA halves the number of sequential steps in the state scan compared with BT=32, at the cost of the extra 32-to-64 merge.
- On T4 there are no tensor-core TF32 dots, so recursive doubling would need IEEE fp32 dots (slow FMA). That is why FLA disables it there. We could still try it with fp16 dot inputs for the 16x16 diagonal blocks if accuracy allows. That would be our own experiment, not something FLA does.

### Gaps
- I found no benchmark in the repo comparing BT=32 and BT=64 on Turing.

## Q3. `chunk_gated_delta_rule_fwd_h` (state-passing scan)

### Takeaway
- **Grid:** one program per (V-block of size BV, sequence, value-head). The full K=128 is kept as two `[64, BV]` fp32 register tiles (`b_h1`, `b_h2`).
- **Per chunk:**
  1. Store h (bf16).
  2. Compute `v_new = u - w @ h` (bf16 dot inputs) and store it in bf16.
  3. Decay: `v_new *= exp2(g_last - g)` per row, and `h *= exp2(g_last)`.
  4. Update: `h += k^T @ v_new`. The raw k is loaded transposed straight from HBM.
- **No kd tensor is needed:** w already contains `exp2(g)`, and the decay is applied to the [BT, BV] v_new tile instead of to k.
- **T4 configs:** BV ∈ {16, 32}, num_stages ∈ {2, 1}, num_warps ∈ {2, 4, 8}.

### Cited Findings
- Grid and indexing: `pid % NV` gives i_v, `pid // NV` gives (i_n, i_h). Grid is `(triton.cdiv(V, meta['BV']) * N * HV,)`. — [chunk_delta_h.py L77-79, L687](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_delta_h.py)
- State tiles: `b_h1 = tl.zeros([64, BV], fp32)`. `b_h2` exists if K>64, `b_h3` if K>128, `b_h4` if K>192, so K ≤ 256 is supported. Comment: "[64, BV] accumulators". — [chunk_delta_h.py ~L91-100](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_delta_h.py)
- Inside the loop, h is stored first with `tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty))`. Here `h` is `k.new_empty(...)`, i.e. bf16, so the stored per-chunk h is the state *before* the chunk's update. — [chunk_delta_h.py L175-210, L677](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_delta_h.py)
- Delta: `b_v = tl.dot(b_w, b_h1.to(b_w.dtype))`, and `b_v = tl.dot(b_w2, b_h2.to(...), b_v)` for the second half. Then `b_v = load(u) - b_v`. If `SAVE_NEW_VALUE`, it stores `v_new` in u's dtype. — [chunk_delta_h.py L220-240](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_delta_h.py)
- Gating:

  ```
  b_g_last = tl.load(g + last_idx * HV)
  b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
  b_g_last = exp2(b_g_last)
  ...
  b_v = b_v.to(k.dtype.element_ty)
  # Interleave per-slice state decay with k loads so gate scaling overlaps key fetch latency
  p_k = k + o_k1[:, None] + o_t[None, :] * (H*K)     # k^T tile [64, BT] loaded directly
  b_k = tl.load(p_k, ...)
  b_h1 *= b_g_last
  b_h1 = tl.dot(b_k, b_v, b_h1)
  ```

  - `last_idx = min((i_t+1)*BT, T) - 1`.
  - [chunk_delta_h.py L241-300](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_delta_h.py)
- Pointer style: plain pointer arithmetic with masks (`o_t[:, None] * (H*K) + o_k[None, :]`). It does not use `tl.make_block_ptr`. — [chunk_delta_h.py](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_delta_h.py)
- Autotune:

  ```
  triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)
      for num_warps in GATED_DELTA_RULE_FWD_H_NUM_WARPS            # [2,4,8] on non-Blackwell NVIDIA
      for num_stages in ([2, 3, 4] if check_shared_mem('ampere') else [2, 1])
      for BV in ([16, 32, 64] if check_shared_mem('ada') else [16, 32])
  key=['H','HV','K','V','BT','USE_G','USE_GK','STATE_V_FIRST']
  ```

  - On Blackwell with Triton < 3.8, num_warps is pinned to [2] because of "a Blackwell tl.dot recurrence race in fwd_h (#945, triton#10590)".
  - [chunk_delta_h.py L26-63](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_delta_h.py)
- An optional `STATE_V_FIRST` layout stores h as [V, K] by transposing at load/store boundaries only. — [chunk_delta_h.py ~L91](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_delta_h.py)

### Inferences
- Our scan (two 64-row fp32 halves, fp16 dot inputs, stores h and vn per chunk) matches FLA's structure closely. The differences worth copying (with credit):
  - (a) Decay v_new rows (`exp2(g_last - g)`) instead of using a precomputed kd. This removes the kd tensor from our prep kernel and its HBM round trip.
  - (b) Load k^T directly via strided pointers.
  - (c) Interleave the `h *= exp2(g_last)` with the k loads.
  - (d) Use exp2 with g pre-scaled by 1/ln2.
  - (e) Store h *before* the update, so the out kernel uses `o = q·h_prev + intra`.
  - (f) Autotune BV ∈ {16, 32} and num_warps ∈ {2, 4, 8} with num_stages ∈ {1, 2} on T4. With B×H=16 heads, small BV (16) gives more programs (8 per head = 128 CTAs at B=1), which matters on a 40-SM T4.
- FLA's u (and therefore v_new) is bf16 and w is bf16. On T4 we must use fp16 for tensor-core dots (Turing has no bf16 MMA), so the same "store in half precision" idea applies with fp16.

### Gaps
- Exactly which config wins on T4 is unknown. No T4 numbers are published in the repo.

## Q4. `chunk_fwd_o`: combining inter-chunk (q·h) and intra-chunk (causal q·kT · v_new)

### Takeaway
- **Grid:** `(NV*NT, B*HV)`. Each program owns a [BT, BV] output tile and loops over K in BK slices. In the same loop it accumulates both `q @ h` and `q @ k^T`, so it recomputes q·kT rather than loading a stored matrix.
- **Epilogue:**
  1. Row-scale `q·h` by `exp2(g)`.
  2. Multiply q·kT by `exp2(g_i - g_j)` and apply the inclusive causal mask.
  3. Compute `o = scale*(q h) + scale*(A_qk @ v_new)`.

### Cited Findings
- Main loop:

  ```
  for i_k in range(tl.cdiv(K, BK)):
      b_q = load q [BT, BK];  b_k = load k^T [BK, BT];  b_h = load h [BK, BV]
      b_o = tl.dot(b_q, b_h, b_o)
      b_A = tl.dot(b_q, b_k, b_A)
  if USE_G:
      b_o = b_o * exp2(b_g)[:, None]
      b_A = b_A * exp2(b_g[:, None] - b_g[None, :])
  m_A = (o_t[:, None] >= o_t[None, :]) & valid
  b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
  ```

  [chunk_o.py L61-163](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_o.py)
- Configs: `{'BK':128,'BV':128}, w=8, s=3` (dropped only on Blackwell with Triton < 3.8), then `{'BK':64,'BV':64}, w=4, s=3`, then `{'BK':32,'BV':32}, w=2, s=3`. Key is `['H','HV','K','V','BT','STATE_V_FIRST']`. No shared-memory gating on this list. A `BKV_LIST = [64,128] if check_shared_mem() else ([32,64] if check_shared_mem('ada') else [32])` is defined in the file, but `_O_CONFIGS` for the forward does not use it. — [chunk_o.py L30-59](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_o.py)
- Comment in code: "to fix mma -> mma layout conversion / already solved by triton v3.2 or higher". — [chunk_o.py ~L159](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_o.py)

### Inferences
- FLA's out kernel needs no `qd` or stored attention matrix. Gating comes from g in registers, and q·kT is recomputed as a side product of the same K loop that computes q·h. Our design (q·kT in the inv kernel, qd in prep, `o = qd h + attn vn` in out) could drop the qd tensor and possibly the stored attn by adopting this pattern.
- With BT=64, BK=BV=128, the kernel needs q [64x128] + kT [128x64] + h [128x128] tiles. That likely exceeds T4's 64 KB smem at num_stages=3. Triton's autotuner skips configs that raise OutOfResources, so in practice the 64/64 or 32/32 configs would be chosen on T4. This is an inference, not verified on hardware.

### Gaps
- No T4 measurements of which config wins.

## Q5. Where l2norm and gates (g cumsum, softplus) are computed

### Takeaway
- **l2norm:** a separate kernel (`l2norm_fwd`) run on q and k before the chunk pipeline in the prefill path. It is fused only in the recurrent/decode kernel.
- **Gate cumsum:** a separate small kernel (`chunk_gate_cumsum_fwd`). It optionally fuses the activation `g = -exp(A_log) * softplus(g + dt_bias)` (`use_gate_in_kernel=True`) and always multiplies the cumsum by `1/ln2`, so every later kernel can use `exp2`.

### Cited Findings
- `if use_qk_l2norm_in_kernel: q, q_rstd = l2norm_fwd(q); k, k_rstd = l2norm_fwd(k)`. — [chunk.py L55-57](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/chunk.py)
- `l2norm_fwd_kernel` computes `b_rstd = 1 / tl.sqrt(tl.sum(b_x * b_x, 1) + eps)` with default `eps=1e-6`. Autotune: `BT in [8,16,32,64,128]`, `num_warps in [1,2,4,8,16,32]`. — [modules/norm/l2norm.py L17-135](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/modules/norm/l2norm.py)
- `chunk_gate_cumsum_fwd` is called with `scale=RCP_LN2`, where `RCP_LN2 = 1.4426950216`. — [chunk_fwd.py L41-51](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/chunk_fwd.py); [utils/constant.py L10](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/utils/constant.py)
- Scalar gate+cumsum kernel:
  - One program per (b*h, chunk), loads [BT] gates.
  - Optional `+ dt_bias`, `b_A = exp(A_log)`, `b_gate = -b_A * softplus(b_g)` (or a lower-bound sigmoid variant).
  - Then `b_o = tl.cumsum(b_gate, axis=0)`, `b_o *= scale`. Reverse cumsum reuses the forward `tl.cumsum` by reversing indices.
  - Autotune: `num_warps in [1,2,4,8]`.
  - [common/gate.py L120-197](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/gate.py)
  - When `use_gate=False`, the wrapper delegates to `chunk_local_cumsum`. — [common/gate.py ~L509-520](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/gate.py)
- Softplus on NVIDIA uses inline PTX: `x > 20 ? x : ln2 * lg2.approx(1 + ex2.approx(x*log2e))`. — [utils/softplus.py](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/utils/softplus.py)
  - Open issue #1776 reports that this form loses small negative values (`softplus(-17)` returns 0 in fp32), which causes state drift over long sequences. A fix using `max(x,0) + log1p(exp(-|x|))` was submitted in PR #1787 and "Verified on a T4". — [Issue #1776](https://github.com/fla-org/flash-linear-attention/issues/1776)
- The `exp2` helper is `tl.math.exp2(x.to(fp32))` by default. With env `FLA_USE_FAST_OPS=1` it is `libdevice.exp2`, and exp/log use the `fast_*f` variants. — [utils/op.py L30-50](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/utils/op.py)

### Inferences
- Our fusion (l2norm as row scales on the q·kT/k·kT dot results, plus the gate cumsum inside the inv kernel) goes beyond what FLA does in prefill.
- Copyable idea: pre-scale the cumsum by 1/ln2 once, then use `exp2` everywhere. This saves a multiply per exp and maps directly to the `ex2.approx` instruction.
- We must not set `FLA_USE_FAST_OPS` or any env var, because the challenge rules forbid changing process-global state. Calling `tl.math.exp2` directly in our own kernel is fine.
- If our reference computes softplus with torch (stable), a naive `log(1+exp(x))` in-kernel could mismatch for very negative inputs (issue #1776). Use the stable form.

### Gaps
- I did not check what eps or softplus form the challenge reference (`gdnbench/reference.py`) uses. Verify that locally.

## Q6. Autotune lists, heuristics, and GPU-specific checks (Hopper, shared-mem gating)

### Takeaway
FLA gates configs on `check_shared_mem(arch)`, which compares the device's max shared memory per block against fixed thresholds: Ada 101376 B, Ampere 166912 B, Hopper 232448 B, default 102400 B. A T4 has 64 KB, so every check is False and T4 always gets the smallest config lists. Hopper and Blackwell get special warp lists. Everything uses `triton.heuristics` for `USE_G`, `IS_VARLEN`, `USE_INITIAL_STATE`, `STORE_FINAL_STATE`, `SAVE_NEW_VALUE`.

### Cited Findings
- `class Backend(Enum): ADA = 101376; AMPERE = 166912; HOPPER = 232448; DEFAULT = 102400`. `check_shared_mem(arch)` returns `max_shared_memory >= Backend.get_shared_memory(arch)` and returns False on exception. — [utils/hardware.py L168-189](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/utils/hardware.py)
- `IS_TF32_SUPPORTED = capability[0] >= 8`. `IS_NVIDIA_BLACKWELL = capability[0] in (10, 12)`. `IS_NVIDIA_HOPPER` is defined around L100. — [utils/hardware.py L100-124](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/utils/hardware.py)
- Heuristics on fwd_h: `USE_G`, `USE_GK`, `USE_INITIAL_STATE`, `STORE_FINAL_STATE`, `SAVE_NEW_VALUE` (`v_new is not None`), `IS_VARLEN`. — [chunk_delta_h.py L44-51](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_delta_h.py)
- Other kernels:
  - `@triton.jit(do_not_specialize=['T'])` (or `['B','T']`) on most kernels avoids recompiling for every sequence length.
  - `fla_cache_autotune` / `autotune_cache_kwargs` persist autotune results.
  - Varlen uses `chunk_indices` (pairs of (seq, chunk)) and `cu_seqlens`.
  - `USE_GRAPH` skips sentinel rows for CUDA-graph-friendly fixed-shape launches.
  - [chunk_fwd_intra.py L66-110](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/chunk_fwd_intra.py); [chunk_delta_h.py](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_delta_h.py)
- Hopper-specific choices:
  - `NUM_WARPS = [2, 4] if IS_NVIDIA_HOPPER else [2, 4, 8]` in chunk_o.
  - The fused-recurrent `BV = 16` on Hopper versus `8` elsewhere.
  - A TileLang "FlashQLA" backend (Qwen Team) registered for Hopper/SM100/SM120 replaces the multi-kernel Triton path there.
  - [chunk_o.py L31](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/common/chunk_o.py); [fused_recurrent.py ~L205-212](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/fused_recurrent.py); [backends/flash_qla.py](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/backends/flash_qla.py)
- TMA paths (`make_tensor_descriptor`) exist in solve_tril for TMA-capable GPUs (Hopper+). They are not relevant on T4. — [solve_tril.py](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/utils/solve_tril.py)

### Inferences
- For T4 specifically, FLA's effective config space is:
  - intra_sub_chunk: num_warps=1, BK ∈ {32, 64}.
  - inter_solve: (BK,BV) ∈ {(32,32), (64,64)}, warps {2, 4}.
  - fwd_h: BV ∈ {16, 32}, warps {2, 4, 8}, stages {1, 2}.
  - fwd_o: the three fixed configs, where the large one probably fails on T4 smem.
- These are good starting points for our own autotune lists. Because the final GPU is unknown, a smem-gated config list like FLA's `check_shared_mem` pattern is a sensible approach. Note: reading `torch.cuda.get_device_properties` or Triton's driver properties is read-only and does not change global state.

### Gaps
- None beyond T4 benchmark data.

## Q7. Recurrent / decode path (`fused_recurrent_gated_delta_rule`)

### Takeaway
- **Structure:** one program per (V-block, sequence, value-head), with BK = next_pow2(K) = 128 covering all of K. BV = 8 (16 on Hopper), num_warps=1, num_stages=3. The fp32 state tile is `[BK, BV]` in registers.
- **Per step:**
  1. Load q, k, v as fp32, l2norm q and k in-kernel (optional), and scale q.
  2. Load beta (optional sigmoid) and the gate (optional fused `-exp(A_log)*softplus(g+dt_bias)`).
  3. Update: `h *= exp(g)`, then `v' = beta*(v - sum(h*k[:,None], 0))`, then `h += k[:,None]*v'`.
  4. Output: `o = sum(h*q[:,None], 0)`.
- **No tensor cores:** all of this is elementwise plus `tl.sum` reductions.
- **In-place state:** `inplace_final_state=True` aliases ht onto h0.

### Cited Findings
- Kernel body:

  ```
  b_h = tl.zeros([BK, BV], fp32);  b_h += load(h0 tile)
  for _ in tl.range(0, T):
      b_q, b_k, b_v = loads (fp32)
      if USE_QK_L2NORM_IN_KERNEL:
          b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6); same for b_k
      b_q = b_q * scale
      if USE_G: (optional fused gate) b_h *= exp(b_g)
      b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
      b_h += b_k[:, None] * b_v
      b_o = tl.sum(b_h * b_q[:, None], 0)
      tl.store(p_o, b_o)
  store ht
  ```

  [fused_recurrent.py L30-182](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/fused_recurrent.py)
- Launch parameters:

  ```
  BK = triton.next_power_of_2(K)
  BV = min(16, next_pow2(V)) if IS_NVIDIA_HOPPER and gk is None and not state_v_first else min(8, next_pow2(V))
  grid = (NV * N * HV,)
  ... num_warps=1, num_stages=3
  ```

  The Hopper comment: "BV=16 runs half as many programs per head as BV=8, so less repeated per-program q/k work; it is faster across measured decode shapes." — [fused_recurrent.py L184-276](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/fused_recurrent.py)
- In-place state: `inplace_final_state=True` sets `final_state = initial_state`. Comment: "Each program loads its slice of h0 before storing the same slice of ht, so they can alias." An `out=` argument allows writing into a preallocated output (inference only). — [fused_recurrent.py ~L222-236](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/fused_recurrent.py)
- No separate "decode-only" GDN kernel was found under `fla/ops/gated_delta_rule` or `fla/ops/common`. The fused recurrent kernel with T=1 is the decode path. — repo grep at commit 3fb9a1a

### Inferences
- For decode (T=1, B×16 heads), FLA's choice of tiny programs (1 warp, BV=8, so 16 programs per head) maximises parallelism and keeps the 128×8 fp32 state slice in registers (32 floats per thread with 32 threads).
- The trade-off is that q/k/l2norm/gate work is recomputed in every one of the 16 V-block programs. The Hopper comment suggests BV=16 can be better. On T4 we should sweep BV ∈ {8, 16, 32} and num_warps ∈ {1, 2, 4}.
- In-place state update (aliasing h0 and ht) avoids allocating and copying a 64 KB-per-head state per step.

### Gaps
- No T4-specific tuning data for the decode kernel exists in the repo.

## Q8. Turing / T4 / sm_75 notes and known `tl.dot` issues; license

### Takeaway
- **T4 status:** FLA does not officially target Turing. Maintainers have said Triton is optimised for Ampere/Hopper and they have no T4s to test on.
- **Known T4 bug:** some FLA kernels hit a Triton "IndexError: map::at" compile error on T4/2080Ti/1650Ti. A user fixed it with `TRITON_F32_DEFAULT=ieee`, which suggests fp32 `tl.dot` with TF32 on sm_75 is the trigger. We cannot set env vars, so we should pass `input_precision="ieee"` explicitly on any fp32 dot.
- **fp16:** FLA does not support fp16 inputs because of range concerns.
- **Contributor testing:** at least one contributor has since verified GDN gate code on a T4.
- **License:** MIT. Credit and keeping the copyright notice are required.

### Cited Findings
- Issue #179 (RWKV7 on Colab T4, Triton 3.1): "IndexError: map::at" in `chunk_dplr_fwd_A_kernel_intra_sub_inter`. It worked on an A4000. Another user saw the same on an RTX 2080Ti and GTX 1650Ti, linked it to triton#3011 and vllm#9850, and wrote "update: just set environment var `TRITON_F32_DEFAULT=ieee`". — [Issue #179](https://github.com/fla-org/flash-linear-attention/issues/179)
- Issue #75 (GLA on T4, map::at). A maintainer said: "Triton is primary optimized for Ampere and Hopper GPUs and it does not have plans to support old GPUs." — [Issue #75](https://github.com/fla-org/flash-linear-attention/issues/75)
- Issue #763 (fp16 for T4/V100). A maintainer said: "This won't work because many of our calculations will exceed the representable range of fp16 ... we can consider using fp32 for computation, but we need to reduce the chunk_size." — [Issue #763](https://github.com/fla-org/flash-linear-attention/issues/763)
- Issue #1776 / PR #1787: the GDN gate softplus fix was "Verified on a T4". — [Issue #1776](https://github.com/fla-org/flash-linear-attention/issues/1776)
- No code path in the current repo mentions Turing, sm_75 or T4. All capability gating is via `capability[0] >= 8` (TF32) and the smem thresholds. — repo grep at commit 3fb9a1a
- License: "MIT License. Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li". Every source file has the header "This source code is licensed under the MIT license found in the LICENSE file". MIT requires including the copyright and permission notice in copies or substantial portions. The README's citation is "FLA: A Triton-Based Library for Hardware-Efficient Implementations of Linear Attention Mechanism". — [LICENSE](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/LICENSE); [README.md](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/README.md)
- The FlashQLA backend file is separately "Copyright (c) 2026 Qwen Team, Alibaba Cloud" (TileLang). It does not apply to T4. — [backends/flash_qla.py](https://github.com/fla-org/flash-linear-attention/blob/3fb9a1aa17aeb31c1d88343f62354af357c40e35/fla/ops/gated_delta_rule/backends/flash_qla.py)

### Inferences
- **fp16 on T4:** our use of fp16 dot inputs (instead of FLA's bf16) is a T4-specific departure. Turing tensor cores support fp16 but not bf16 MMA. Watch for overflow in v/u/v_new/h:
  - q and k are l2-normalised, so they are safe.
  - The state h and the v values are the risk. Keep h in fp32 in registers and convert to fp16 only for dot inputs, as both FLA and we already do.
- **Avoid TF32 on sm_75:** avoid `tl.dot` on fp32 inputs with default/TF32 precision. Use `input_precision="ieee"` (our prep already does) or cast to fp16. This sidesteps the map::at class of bugs without touching env vars.
- **Crediting FLA:** our code and the methodology PDFs should credit FLA (MIT, Yang/Zhang/Li, with a repo link and commit hash) for each borrowed technique:
  - WY/UT-transform chunking with w/u.
  - Hierarchical 16x16 forward-substitution inverse plus dot-based block merge.
  - The fwd_h structure: `v_new = u - w h`, decaying v_new by `exp2(g_last-g)` instead of k, and `h *= exp2(g_last)`.
  - The fwd_o structure: recompute q·kT in the same K loop as q·h, then apply exp2 gating and the causal mask.
  - exp2 with g pre-scaled by 1/ln2.
  - Fused recurrent decode layout.
  - Include the MIT copyright notice if any code is copied verbatim.

### Gaps
- I did not inspect triton#3011 or vllm#9850 directly. The link between the map::at bug and TF32 on Turing rests on the issue commenter's report.
- No official FLA statement exists on minimum supported compute capability.
