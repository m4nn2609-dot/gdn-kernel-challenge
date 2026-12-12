# Chunked Gated Delta Rule papers: concrete speed ideas for our gdn_prefill / gdn_decode

Scope: GDN (2412.06464), DeltaNet chunkwise (2406.06484) + Songlin Yang's blog, GLA/FlashLinearAttention (2312.06635), Kimi Delta Attention (2510.26692), Mamba-2/SSD (2405.21060) + Tri Dao's blog, and the open-source flash-linear-attention (FLA) kernels these papers ship. The papers say very little about kernel tuning, so most concrete numbers come from the FLA kernel source. FLA is MIT-licensed, "Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li" ([FLA chunk.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/chunk.py)). Any idea or code taken from it must be credited in docs/gdn_prefill.pdf / docs/gdn_decode.pdf.

Our kernels, for reference: prefill uses BT=32 (two 16-row halves) and runs 4 kernels: inv (qkT, kkT, Tinv), prep (w, u, qd, kd), scan (sequential over chunks; stores fp16 h and vn), and out (o = qd h + attn vn). Decode runs one program per (seq, head, BV cols) and holds an fp32 state slice.

---

## Q1. Gated DeltaNet (2412.06464): gated chunkwise form, chunk size, kernel structure, stability

### Takeaway
GDN's chunkwise algorithm is the DeltaNet UT/WY algorithm with chunk-local cumulative decays. The decay goes in three places: a Γ_ij = γ_i/γ_j mask on KKᵀ inside the inverse, a "decay to chunk start" factor γ_r on q and w, and a "decay to chunk end" factor γ_C/γ_r on k. That is exactly what our inv/prep/scan/out kernels already do. The paper gives no chunk size, no kernel-split details and no stability tricks beyond L2-normalising q and k. The concrete engineering lives in FLA.

### Cited Findings
- Recurrence: S_t = S_{t-1}(α_t(I − β_t k_t k_tᵀ)) + β_t v_t k_tᵀ. Chunk form: Ũ = [I + strictLower(diag(β)(Γ ⊙ KKᵀ))]⁻¹ diag(β) V, with Γ_ij = γ_i/γ_j, where γ is the cumulative product of α *from the first position of each chunk* (chunk-local) — [GDN arXiv HTML](https://arxiv.org/html/2412.06464)
- "Arrow" operations: q←_r = γ_r q_r (and likewise w←); k→_r = (γ_C/γ_r) k_r; S→ = γ_C S. State update: S_[t+1] = S→_[t] + (Ũ − W← S_[t]ᵀ)ᵀ K→. Output: O = Q← Sᵀ + (QKᵀ ⊙ M)(Ũ − W← Sᵀ), where the mask M is combined with Γ — [GDN arXiv HTML](https://arxiv.org/html/2412.06464)
- The form is "rich in matrix multiplications", which allows tensor-core use. The decay-only case is "largely equivalent" to Mamba2's SSD. The paper describes no kernel fusion, tiling or chunk size — [GDN arXiv HTML](https://arxiv.org/html/2412.06464)
- Stability: q and k are L2-normalised "for training stability". Gamma ratios are written as γ_i/γ_j, with no explicit log-space or clamping discussion in the text — [GDN arXiv HTML](https://arxiv.org/html/2412.06464)
- Appendix A proves the gated WY form only by induction on the first chunk, with S_t = Σ_{i≤t}(γ_t/γ_i) u_i k_iᵀ. There is no pseudocode. Head dim 128 was chosen as the best quality/efficiency trade-off — [GDN arXiv HTML, appendix](https://arxiv.org/html/2412.06464)
- Speed: on H100 (1.3B models), GDN throughput is "essentially the same" as DeltaNet's and slightly slower than Mamba2 (2–3K tok/s). The gated delta rule adds only "marginal overhead" over the plain delta rule — [GDN arXiv HTML](https://arxiv.org/html/2412.06464)
- In FLA's real GDN forward, the chunk size defaults to 64 (16, 32 or 64 allowed). The kernel sequence is: gate cumsum (scaled by `RCP_LN2`, i.e. base-2 log domain) → `chunk_gated_delta_rule_fwd_intra` (gives w, u, A) → `chunk_gated_delta_rule_fwd_h` (gives h, v_new, final_state) → `chunk_fwd_o` — [FLA chunk_fwd.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/chunk_fwd.py), [FLA chunk.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/chunk.py)
- FLA can optionally compute the gate in-kernel as −exp(A_log)·softplus(a + dt_bias), and the cumsum takes A_log/dt_bias when `use_gate_in_kernel` is set. This is the same gate as our model's — [FLA chunk_fwd.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/chunk_fwd.py), [FLA fused_recurrent.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/fused_recurrent.py)

### Inferences
- Our 4-kernel split matches FLA's 4 stages (cumsum+intra ≈ our inv+prep; fwd_h ≈ our scan; fwd_o ≈ our out). The main structural differences are BT=64 vs our 32, and FLA folding the gate into v_new and o instead of writing separate kd/qd tensors (see Q3).
- **Gate cumsum in log2 domain + exp2 (applies, small gain).** FLA scales the cumsum by 1/ln2 once and then uses `exp2` everywhere. On NVIDIA, `exp` lowers to `ex2.approx` plus a multiply, so this saves one FMUL per exponential. It is mathematically identical and the error is far below 1.5e-2. Expect a small gain; it matters most in the BT×BT decay-mask computations.
- **Fuse the gate computation into the kernel (applies, small gain).** Computing g = −exp(A_log)·softplus(a+dt_bias) and beta = sigmoid(b) inside the inv kernel saves separate PyTorch elementwise launches and their HBM round-trips. This matters for short prompts, where launch overhead dominates.

### Gaps
- The GDN paper never states the chunk size used in experiments, or kernel-level timings. Throughput numbers are only in figures.
- No source found giving FLA GDN kernel timings on a T4 / sm_75.

---

## Q2. DeltaNet chunkwise (2406.06484 + Songlin Yang blog): WY vs UT, computing (I+A)⁻¹, recomputation, chunk size, kernel split

### Takeaway
Plain WY recurrences for w and u are sequential and cannot use tensor cores. The UT transform T = (I + tril(diag(β)KKᵀ, −1))⁻¹ diag(β) turns them into W = TK and U = TV matmuls. T is inverted by forward substitution, and in FLA by *blocked* forward substitution: 16×16 diagonal blocks, merged with −Ai22·A21·Ai11. That is the same scheme as our v4. Chunk sizes are 64 or 128 in the paper and 64 by default in FLA. FLA also offers a loop-free "recursive doubling" 16×16 inverse that we could try.

### Cited Findings
- The WY form S_t = Σ u_i k_iᵀ avoids materialising d×d states. But the w/u recurrences (Eq. 7) "are fully recurrent and thus cannot use tensor cores written as is", so the paper uses the UT transform: T = (I + tril(diag(β)KKᵀ, −1))⁻¹ diag(β), W = TK, U = TV — [DeltaNet arXiv HTML](https://arxiv.org/html/2406.06484)
- The inverse is computed by forward substitution. The paper text does not describe a blocked scheme — [DeltaNet arXiv HTML](https://arxiv.org/html/2406.06484); the blog says the structure "allows us to efficiently compute its inverse through forward substitution" and "avoids the need for general matrix inversion" — [Songlin Yang blog, DeltaNet part 2](https://sustcsonglin.github.io/blog/2024/deltanet-2/)
- Chunk size C is "set to a small constant (usually 64 or 128)". Cost is O(LCd + Ld²) with L/C sequential steps — [DeltaNet arXiv HTML](https://arxiv.org/html/2406.06484). The blog says C should be a multiple of 16 for tensor cores — [blog](https://sustcsonglin.github.io/blog/2024/deltanet-2/)
- States are checkpointed only every C steps, and each chunk restarts from its checkpoint, so chunks are parallel given checkpoints. The scan only produces S_0, S_C, S_2C, … — [blog](https://sustcsonglin.github.io/blog/2024/deltanet-2/)
- The implementation is in Triton, adapting FlashLinearAttention for the state/output steps. Hidden states are recomputed in the backward pass to save memory (training only) — [DeltaNet arXiv HTML](https://arxiv.org/html/2406.06484)
- Hardware notes: the speedup over the recurrent form grows with sequence length and head dim, thanks to sequence-level parallelism and tensor cores. DeltaNet training still lags GLA because the state-to-state dependency forces a reduction over the head dimension inside the kernel — [DeltaNet arXiv HTML](https://arxiv.org/html/2406.06484)
- The recurrent kernel's parallelism comes only from the batch and head dimensions, so it underuses SMs when batch×heads is small — [blog](https://sustcsonglin.github.io/blog/2024/deltanet-2/)
- **FLA `solve_tril` (concrete blocked inverse):**
  - It supports BT ∈ {16, 32, 64}. It negates and masks A to strictly lower, then runs 16×16 forward substitution starting at row 2 (rows 0–1 are already exact): `b_a += tl.sum(b_a[:, None] * b_A, 0)`, with the row written back via `tl.where`.
  - The 32×32 merge is `Ai21 = -dot(dot(Ai22, A21), Ai11)`.
  - The 64×64 merge does sub-diagonals first, then longer-range blocks, e.g. `Ai41 = -Ai44·(A41·Ai11 + A42·Ai21 + A43·Ai31)`.
  - Grid is `[NT, B*H]`. Autotuning covers num_warps {1,2,4,8} × num_stages {2..5}, and the output is fp32 by default.
  - Source: [FLA solve_tril.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/utils/solve_tril.py)
- **Recursive doubling alternative (FLA):** `recursive_doubling_16x16` replaces the per-row loop. It starts from 2×2 blocks and doubles to 16×16 with `M_{k+1} = M_k + (M_k @ N_k) @ M_k`, at 2 `tl.dot`s per level (6 in total). FLA uses it when the dot precision is not `'ieee'`, and it is exact algebra, not an approximation — [FLA solve_tril.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/utils/solve_tril.py)
- **Precision:** `solve_tril` loads tiles as fp32 and defaults to `input_precision='ieee'`. The newer intra kernel defaults to `'tf32x3'` for the diagonal and `'bf16x3'` for dots, but only on GPUs with TF32 support and Triton ≥ 3.6; otherwise it falls back to `'ieee'`/`'tf32'` — [FLA solve_tril.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/utils/solve_tril.py), [FLA chunk_fwd_intra.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/chunk_fwd_intra.py)
- **FLA fuses KKᵀ + inverse + W/U for GDN, depending on chunk size:**
  - BT=64: `intra_sub_chunk` then `inter_solve`, and the latter writes w and u directly (no separate `solve_tril`).
  - BT=32: `intra_sub_chunk` does the full 32×32 solve, then `chunk_gated_delta_rule_fwd_wy`.
  - BT=16: `chunk_scaled_dot_kkt_fwd` → `solve_tril` → wy.
  - The intra kernel uses BC=16 sub-blocks in 32-row diagonal blocks, `num_warps=1`, BK ∈ {32,64} and num_stages ∈ {2,3}. It stores fp32 diagonal inverses `Ai` so that the inter kernel does not reuse the rounded A.
  - Source: [FLA chunk_fwd_intra.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/chunk_fwd_intra.py)

### Inferences
- **Our inverse is already the FLA scheme** (16×16 forward substitution + −T22·A21·T11). Remaining ideas:
  1. **Try recursive doubling for the 16×16 blocks (applies to T4, possibly moderate gain on the inv kernel).** 14 serial loop iterations, each with a broadcast-multiply, a reduction and a `tl.where`, become 6 small `tl.dot`s with no loop-carried dependency. On T4, fp32 `tl.dot` with 'ieee' precision runs on CUDA cores (T4 has no TF32), but 16×16×16 dots are tiny. The likely win is fewer serial steps and less register shuffling. It is exact algebra, so accuracy is unchanged up to fp32 rounding; validate against tolerance anyway.
  2. **Use fp32 ('ieee') dots for the T-merge products, as FLA does by default.** Keep fp16 only for qkᵀ/kkᵀ, where q and k are L2-normalised and bounded. Tinv entries are not bounded by 1, so fp16 merges could cost accuracy. FLA's 'tf32x3'/'bf16x3' modes need Ampere+ tensor cores and do **not** apply to T4.
  3. **Fuse inv + prep (applies, small–moderate gain).** FLA's BT=64 path writes w/u straight out of the solve kernel. That removes the HBM round-trip of Tinv (and maybe attn), plus one kernel launch. This is most visible at small batch / short prompts, where launches dominate.
  4. **Keep fp32 diagonal-block inverses in registers** and do not round A before using it, as FLA's `Ai` does. This is an accuracy safeguard if we move to BT=64.
- **Chunk size 64 (applies, likely moderate gain, needs a benchmark).** The scan is the only sequential part, and BT=64 halves its number of steps. It also halves the h tensor: per chunk, 16 heads × 128×128 × 2 B = 512 KB. For T=4096 at BT=32 that is 128 chunks ≈ 64 MB written by the scan and read again by out ≈ 128 MB of traffic. At ~320 GB/s that is ≈ 0.4 ms per sequence on T4 (back-of-envelope, not measured); BT=64 halves it. The cost is a 64×64 inverse (a 4-block merge as above) and more shared memory and registers. T4 has only 64 KB of shared memory, so BT=64 tiles must fit; FLA itself restricts BV to {16,32} on non-Ada shared-memory budgets. BT ∈ {32, 64} is worth making a constexpr and timing both.
- **WY-without-UT (sequential w/u) does not apply.** It is the slow form the paper explicitly avoids.
- **Backward-pass recomputation does not apply.** Inference only, so no backward.

### Gaps
- The DeltaNet paper's Appendix D pseudocode (Fig. 8) was not readable in the fetched HTML.
- No published comparison of recursive doubling vs forward substitution speed on pre-Ampere GPUs.

---

## Q3. GLA / FlashLinearAttention (2312.06635): materialisation, secondary chunking, chunk size, tensor cores, I/O

### Takeaway
FLA has two modes:
- **Materialised:** store every chunk's state to HBM, then compute outputs in parallel over chunks. This is our current design: it gives sequence-level parallelism at a 10–20% memory cost.
- **Non-materialised:** keep the state in SRAM and emit outputs inside the sequential loop. This is better when batch×heads is large.

GLA's secondary chunking exists only because of *per-channel* gates. With our *scalar* gate it is unnecessary, but its stability rule (never divide by cumulative decay; use exp of masked log-differences) directly applies.

### Cited Findings
- Non-materialised version: computes chunk outputs sequentially, keeping the state in SRAM. It parallelises over batch, heads and head dims, "lacks sequence-level parallelism", is memory-efficient, and suits large batch — [GLA arXiv HTML](https://arxiv.org/html/2312.06635)
- Materialised version: runs the inter-chunk recurrence first and stores all S_[n] in HBM, then computes all O_[n] in parallel (`ParFor`). This gives sequence-level parallelism and raises the memory footprint by ~10–20% — [GLA arXiv HTML](https://arxiv.org/html/2312.06635)
- Benchmark: on H100, B=32, 16 heads, head dim 64, chunk 64, both versions are "substantially faster" than FlashAttention-2, even at 1K length (no exact numbers in the text) — [GLA arXiv HTML](https://arxiv.org/html/2312.06635)
- Stability: the naive (Q⊙B)(K/B)ᵀ is unstable because K/B explodes when cumulative decay is small. The fix is log space, P_ij = Σ_k Q_ik K_jk exp(log B_ik − log B_jk) for i ≥ j, with chunk-relative decays Λ (relative to the chunk start) and Γ (relative to the chunk end) — [GLA arXiv HTML](https://arxiv.org/html/2312.06635)
- Secondary chunking: inter-sub-chunk blocks use half-precision tensor-core matmuls, while intra-sub-chunk blocks stay in fp32 log space. This is needed for *vector* (per-channel) gates. Chunk size is 64, and tensor cores need multiples of 16 — [GLA arXiv HTML](https://arxiv.org/html/2312.06635)
- **FLA `chunk_fwd_o` (output kernel):**
  - Grid is `(cdiv(V,BV)*NT, B*HV)`, i.e. parallel over value blocks × chunks × batch-heads. Configs: {BK=64, BV=64, 4 warps, 3 stages}, {BK=32, BV=32, 2 warps, 3 stages}, {BK=128, BV=128, 8 warps}.
  - It *recomputes* qkᵀ in the kernel: `b_o = tl.dot(b_q, b_h, b_o)` and `b_A = tl.dot(b_q, b_k, b_A)` inside one loop over K blocks. No stored attention matrix is passed in.
  - The gate is applied as `b_o *= exp2(g)[:, None]` and `b_A *= exp2(g[:,None] - g[None,:])`, then the causal mask `o_t[:,None] >= o_t[None,:]` is applied with `tl.where`.
  - Finally `o = b_o*scale + dot(b_A.to(v.dtype), v_new)*scale`.
  - Source: [FLA chunk_o.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/common/chunk_o.py)
- **FLA `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` (scan):**
  - Grid is `cdiv(V,BV)*N*HV`. Each program walks all chunks sequentially. K is split into 64-row fp32 accumulators `b_h1, b_h2` (for K=128).
  - BV ∈ {16, 32}, or {16, 32, 64} on Ada-class shared memory. num_warps ∈ {2, 4, 8}. num_stages ∈ {2, 3, 4} on Ampere-class shared memory, otherwise {2, 1}.
  - Per chunk:
    1. Store h (cast to k dtype) *before* the update.
    2. `v_new = u - dot(w, b_h.to(w.dtype))`, chaining both K-halves into one accumulator.
    3. Scale v_new by `exp2(g_last - g)` (masked), and decay the state by `exp2(g_last)`.
    4. Cast v_new to k dtype and update `b_h = tl.dot(k, v_new, b_h)`, with **raw k** (no pre-decayed k tensor).
  - A comment notes interleaving the state decay with k loads to hide latency.
  - Source: [FLA chunk_delta_h.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/common/chunk_delta_h.py)

### Inferences
- **Drop the qd and kd tensors (applies, moderate gain on memory traffic).** FLA never writes q·e^g or k·e^(g_last−g) to HBM:
  - In the scan, scale the rows of vn by e^(g_last − g_r) and use raw k in kᵀvn. This equals kdᵀvn, since the scalar row factor can sit on either operand.
  - In out, multiply the qh rows by e^(g_r) and the attention by the masked e^(g_i − g_j).
  - This removes 2 × T×H×128 × 2 B of writes in prep and the matching reads in scan/out. It also makes prep lighter, so it is easier to fuse into inv. The math is identical; only rounding order changes, which is well within 1.5e-2.
- **Recompute qkᵀ in the out kernel instead of storing attn (applies, small gain or neutral).** FLA recomputes it because K=128 dots are cheap on tensor cores, while a BT×BT store/load costs bandwidth and memory. On T4 fp16 tensor cores this is likely neutral to a slight win. Worth trying only if attn is currently stored as a separate tensor.
- **Non-materialised (fused scan+out) path for large batch (applies, potentially large gain at batch 64 / long T).** A scan program owning value columns [BV] already holds the full S[:, BV] (all K rows), vn[:, BV] and the chunk's gates. So it can compute o[:, BV] = (q·e^g) S[:, BV] + mask(qkᵀ·decay) vn[:, BV] in the loop. That skips h's HBM write and read entirely (~128 MB per 4096-token sequence at BT=32, per the estimate in Q2) and also the vn round-trip. The trade-off is that qkᵀ is recomputed once per BV block, and the sequential loop gets longer.
  - When to use it: the GLA paper says non-materialised is better at large batch. At B=1 our scan has only 16×(128/BV) programs (64 at BV=32) on T4's 40 SMs, so keep the materialised path there.
  - Dispatching on B·H (shape-based, not data-based) is allowed. It does not detect test inputs.
- **Stability rules to keep (correctness, not speed):**
  1. Only ever compute e^(g_i − g_j) for i ≥ j, and select with `tl.where(mask, exp(...), 0)` rather than multiplying by a 0/1 mask. For j > i, exp(positive) can overflow to inf, and inf·0 = NaN. FLA uses `tl.where`.
  2. Never form k / e^(g_cum). With chunk-local cumsums every exponent we use is ≤ 0, so values stay in [0, 1].
- **Secondary-level chunking does not apply to our scalar gate.** With a scalar per-token gate the decay factors out as a BT×BT mask on QKᵀ, so everything stays on half-precision tensor cores. KDA's paper says the same (see Q4).
- **Scan tuning on T4 (applies, small–moderate gain):**
  - Autotune BV ∈ {16, 32}, num_warps ∈ {2, 4} and num_stages ∈ {1, 2}. FLA uses the {2, 1} stage set on non-Ampere shared memory, which suggests deep pipelining does not fit T4's 64 KB.
  - Split K=128 into two 64-row accumulators, which may lower register pressure.
  - Do `w @ S` as an fp16 `tl.dot` with an fp32 accumulator, as FLA does (`b_h.to(b_w.dtype)`).
  - Store h *before* the update, so out can use h directly.

### Gaps
- The sub-chunk size for GLA secondary chunking, and the exact speed numbers, were not in the fetched text.
- No source quantifies materialised vs non-materialised timing on T4 or at small batch.

---

## Q4. Kimi Delta Attention (2510.26692): kernel-efficiency improvements, and what carries over to scalar-gate GDN

### Takeaway
KDA's kernel gains (~2× over general DPLR) come from constraining DPLR so that fine-grained, per-channel gates need fewer secondary-chunk computations and no 1/Γ divisions. Scalar-gate GDN is *already* the cheap special case, so almost nothing new carries over. The useful confirmations: C=64, the UT transform to cut non-matmul FLOPs, forward substitution, and a recurrent kernel for decode.

### Cited Findings
- KDA uses the WY representation plus a UT transform "to reduce non-matmul FLOPs, which is crucial to enable better hardware utilization": M = (I + StrictTril(diag(β)(Γ⊙K)(K/Γ)ᵀ))⁻¹ diag(β), W = M(Γ⊙K), U = MV. The inverse is computed by forward substitution — [KDA arXiv HTML](https://arxiv.org/html/2510.26692)
- Chunk updates: S_{t+1} = Diag(γ^C) S_t + (Γ⊙K)ᵀ(U − W S_t). Output: O = (Γ⊙Q)S + Tril((Γ⊙Q)(K/Γ)ᵀ)(U − WS) — [KDA arXiv HTML](https://arxiv.org/html/2510.26692)
- Constraining DPLR (a = βk, b = k⊙α) avoids the 1/Γ division that causes instability. It cuts second-level chunk matrix computations "from four to two" and eliminates "three additional matrix multiplications", improving operator efficiency "roughly 100%" over DPLR. Fig. 2 shows nearly 2× over DPLR up to 64k (batch 1, 16 heads) — [KDA arXiv HTML](https://arxiv.org/html/2510.26692)
- GLA-style log-domain + full-precision secondary chunking "blocks half-precision matmuls and slows the operator" — [KDA arXiv HTML](https://arxiv.org/html/2510.26692)
- FLOPs per head: 6Td² + 3TCd + TC² with C=64, d_k = d_v = 128 — [KDA arXiv HTML](https://arxiv.org/html/2510.26692)
- Prefill latency of Kimi Linear is "virtually indistinguishable" from GDN-H. Decode switches to the recurrent kernel. Kernels and vLLM integration are open-sourced in FLA — [KDA arXiv HTML](https://arxiv.org/html/2510.26692)

### Inferences
- **Per-channel gate machinery (secondary chunking, Γ⊙K and K/Γ handling) does not apply.** We have a scalar gate, so Γ ⊙ KKᵀ is just a BT×BT elementwise mask. That is already the minimum-work form, so there is no KDA-specific speedup for us.
- **The FLOP formula is a useful roofline.** With d=128 and C=32, the TC² and 3TCd terms are small next to 6Td², so most work sits in the d×d state ops (w·S, kᵀvn, q·h). Growing C to 64 adds intra-chunk FLOPs (3TCd: 3·64·128 vs 6·128² → ~25% of the state term) but halves sequential steps. This is an inference, not a measured number.
- "Same prefill latency as GDN" means the KDA paper gives no evidence of a faster GDN kernel than FLA's.

### Gaps
- The KDA paper (fetched portion) has no kernel benchmark against GDN or FlashAttention, and no mention of gate clamping/lower bounds.

---

## Q5. Mamba-2 / SSD (2405.21060): chunked scan decomposition and fusion; mapping to our 4 kernels

### Takeaway
SSD's four steps map onto ours as follows:
1. **Intra-chunk diagonal blocks** → our out kernel's attn·vn term (plus inv/prep).
2. **Chunk states** (zero initial state) → no direct equivalent. Delta-rule state updates depend on S itself (vn = u − wS), so our scan must do steps 2+3 together sequentially.
3. **State passing** → our scan.
4. **Output from states** → our out kernel's qd·h term.

Mamba-2's Triton forward is five separate kernels with fp32 states/CB, so we are not "under-fused" relative to it. Its main stability lesson is to use chunk-local cumsums.

### Cited Findings
- The four steps: (1) intra-chunk outputs assuming zero initial state; (2) per-chunk final states assuming zero initial state; (3) state passing over chunk final states with any scan; (4) output contribution from each chunk's true initial state. Steps 1, 2 and 4 are matmuls that are fully parallel. Step 3 runs on a sequence ~100× shorter and is "a small fraction" of time — [Tri Dao blog, Mamba-2 part III](https://tridao.me/blog/2024/mamba2-part3-algorithm/)
- Minimal code: `L = torch.exp(segsum(A))`, `decay_states = torch.exp(A_cumsum[..., -1:] - A_cumsum)`, `state_decay_out = torch.exp(A_cumsum)`, block_len=64 by default — [Tri Dao blog](https://tridao.me/blog/2024/mamba2-part3-algorithm/)
- Stability: products of decays underflow, and naive log-cumsum subtraction suffers catastrophic cancellation over long sequences. The "stable segsum" avoids the subtraction. The blog shows only the "naive" version — [Tri Dao blog](https://tridao.me/blog/2024/mamba2-part3-algorithm/)
- The Triton forward runs `_chunk_cumsum_fwd` (dt bias/softplus/clamp + cumsum) → `_chunk_state_fwd` (states fp32) → `_state_passing_fwd` (output cast to `state_dtype` or C.dtype by default) → `_bmm_chunk_fwd` (CB in fp32) → `_chunk_scan_fwd` (output + D skip + z gate). Each is a separate kernel, with no fusion comments — [mamba ssd_combined.py](https://raw.githubusercontent.com/state-spaces/mamba/main/mamba_ssm/ops/triton/ssd_combined.py)
- Paper claims: SSD is 2–8× faster than Mamba-1's selective scan, competitive with FlashAttention-2, and crosses over around 2K — [Mamba-2 arXiv HTML](https://arxiv.org/html/2405.21060)

### Inferences
- **We cannot use SSD's parallel/associative scan for step 3.** For the delta rule the chunk transition (I − W Kᵀ, decayed) is a full d×d matrix. Composing transitions would need d×d × d×d matmuls per pair, far more work than our sequential scan. So the sequential scan is correct for us. SSD's "step 3 is cheap" argument only partly holds: our scan does real d×d work per chunk (w·S and kᵀvn).
- **Keep cumsums chunk-local (applies; we already do).** Within a 32- or 64-token chunk, cancellation in g_i − g_j is negligible in fp32.
- **Fold the gate computation into the first kernel** (Mamba's `_chunk_cumsum_fwd` does dt_bias + softplus + cumsum in one kernel). Same idea as in Q1.
- **Storing h in fp16 is in line with Mamba-2,** which by default casts passed states to the activation dtype (C.dtype). Here, though, the reference tolerance (o rel L2 1.5e-2) is the real constraint: keep the fp32 accumulators in the scan.

### Gaps
- The full SSD paper Section 6/8/9 text (stable segsum code, kernel-level benchmarks) was not reached in the fetched portion. The stable segsum implementation is unconfirmed.

---

## Q6. Decode: recurrent-step kernels, state layout, memory-bound updates

### Takeaway
The papers say almost nothing about decode kernels beyond "use the recurrent form". The concrete design is FLA's `fused_recurrent_gated_delta_rule`, which matches ours in structure:
- one program per (BV value block, seq, head), with the full K=128 in the block;
- fp32 state;
- **very small BV (8; 16 on Hopper) with num_warps=1**, to spread the memory-bound work over many programs;
- L2-norm, scale, gate (−exp(A_log)·softplus) and sigmoid(beta) computed in-kernel;
- optional in-place state update and a choice of [K,V] or [V,K] state layout.

### Cited Findings
- Grid is `(NV*N*HV,)` with `NV = cdiv(V, BV)`. BK = next_pow2(K) (whole key dim). BV = 8 by default, or 16 on Hopper with no gk and [K,V] layout (comment: reduces repeated per-program q/k work). Launch uses `num_warps=1, num_stages=3` — [FLA fused_recurrent.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/fused_recurrent.py)
- Per step:
  1. Load q/k/v and cast to fp32.
  2. Optional in-kernel L2 norm, `q / sqrt(sum(q*q) + 1e-6)`, then `q *= scale`.
  3. beta = sigmoid(b) when `APPLY_BETA_SIGMOID`.
  4. g computed in-kernel as `-exp(A_log)*softplus(a + dt_bias)` when `use_gate_in_kernel`, then decay `b_h *= exp(b_g)`.
  5. `v = beta*(v - sum(h*k))`, `h += outer`, `o = sum(h*q)` (output read *after* the update).

  — [FLA fused_recurrent.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/fused_recurrent.py)
- State is accumulated in fp32 registers and stored back in the output tensor's dtype. `inplace_final_state=True` aliases `ht` to `h0`, which is safe because each program loads its slice before storing it. `STATE_V_FIRST` selects a [V,K] layout — [FLA fused_recurrent.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/fused_recurrent.py)
- The recurrent kernel's parallelism comes only from batch×heads (×V blocks), so SMs are underused when batch×heads is small — [Songlin Yang blog](https://sustcsonglin.github.io/blog/2024/deltanet-2/)
- KDA decodes with the recurrent kernel and constant state (d_k × d_v = 128×128 per head) — [KDA arXiv HTML](https://arxiv.org/html/2510.26692)

### Inferences
- **Memory-bound floor.** Each head reads and writes a 128×128 fp32 state = 64 KB + 64 KB. At batch 64: 64·16·128 KB ≈ 134 MB per decode step per layer → ≈ 0.42 ms at ~320 GB/s on T4. At batch 1: 2 MB → ~6.5 µs, where launch latency dominates. The decode kernel can only approach this floor (back-of-envelope; not from a source).
- **Small BV + num_warps=1 (applies, likely gain at small batch).** At B=1 we have 16 heads. With BV=8 that gives 16·16 = 256 programs, enough to cover T4's 40 SMs several times over and to have many loads in flight, which is what memory-bound code needs. Larger BV gives too few programs at B=1. Each program re-loads q and k (128 values each, cheap), which is FLA's stated reason for preferring BV=16 on Hopper. Benchmark BV ∈ {8, 16, 32} × num_warps ∈ {1, 2, 4} at B=1 and B=64; a shape-based choice is allowed.
- **Coalescing / layout.** With a [K,V] row-major state and a BV=8 column slice, each of the 128 rows is a separate 32-byte segment (8 fp32 values). That is 32 B per row, the minimum sector size, so it is not wasteful at the sector level, but it means 128 separate rows per program. A [V,K] layout makes each program's slice one contiguous 4 KB block. We can only choose the layout if the interface/reference allows it. **Check the reference's state layout before changing anything:** the state format is fixed by the interface and must match exactly within tolerance.
- **In-place state update (applies only if the interface allows it).** Writing the new state into the input buffer avoids allocating a fresh 64 KB×heads×batch tensor each step, plus any extra copy. Safe per FLA's argument (each program reads its slice before writing it). Must not violate the "no caching between calls" rule; in-place on the caller's state tensor is not caching, but confirm what the harness expects (does it reuse the input state for checking?).
- **Fuse the prologue into the decode kernel (applies, gain mostly at small batch).** In-kernel L2 norm of q/k, the scale, sigmoid(b) and the gate −exp(A_log)·softplus(a+dt_bias) remove several tiny elementwise launches per layer. At batch 1 these launches likely cost more than the state update itself (~µs each). Careful: the eps and the order of L2-norm must match `gdnbench/reference.py` exactly (FLA uses +1e-6 inside the sqrt).
- **Order of ops:** decay → kv = Sᵀk → delta = β(v − kv) → S += k deltaᵀ → o = Sᵀq (after the update). Our decode already follows this order. The output must use the updated state, as in FLA.
- **Not applicable:** chunking for decode (T=1); tensor cores for decode (these are matrix-vector ops, memory-bound); bf16/TF32 tricks (state must stay fp32).

### Gaps
- No paper benchmarks decode-kernel variants (BV, layout, warps). The FLA settings are code defaults, not published measurements.
- Whether the challenge interface allows in-place state updates, or a [V,K] state layout, has to be checked against `gdnbench/reference.py` and CODEBASE.md (not researched here).

---

## Q7. Ranked shortlist of ideas for our kernels (synthesis)

### Takeaway
Ideas with the most expected value for our T4 prefill, in order:
1. Remove the qd/kd tensors by gating vn and o in-kernel (FLA style).
2. Benchmark BT=64 against BT=32.
3. Fuse inv+prep, and the gate/beta computation, into one intra kernel.
4. Add a fused scan+out (non-materialised) path for large B·H.
5. Try recursive doubling for the 16×16 inverses.
6. Autotune scan BV/warps/stages for 64 KB of shared memory.
7. Use log2-domain gates with exp2.

For decode: small BV with num_warps=1, an in-kernel prologue (L2 norm, gate, beta), and in-place/coalesced state if the interface allows. All of these are exact reformulations, not approximations.

### Cited Findings
- FLA gates v_new with `exp2(g_last - g)` and uses raw k in the scan; chunk_o applies `exp2(g)` to q·h. No pre-decayed q/k tensors are written — [FLA chunk_delta_h.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/common/chunk_delta_h.py), [FLA chunk_o.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/common/chunk_o.py)
- FLA's default chunk is 64; the DeltaNet paper uses 64 or 128 — [FLA chunk_fwd.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/chunk_fwd.py), [DeltaNet arXiv](https://arxiv.org/html/2406.06484)
- FLA's BT=64 GDN path writes w and u directly from the solve kernel — [FLA chunk_fwd_intra.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/chunk_fwd_intra.py)
- Non-materialised is preferred at large batch; materialised gives sequence parallelism for a 10–20% memory cost — [GLA arXiv](https://arxiv.org/html/2312.06635)
- Recursive doubling builds the 16×16 inverse with 6 `tl.dot`s instead of a row loop — [FLA solve_tril.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/utils/solve_tril.py)
- Decode uses BV=8, num_warps=1, and in-kernel l2norm/gate/sigmoid — [FLA fused_recurrent.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/fused_recurrent.py)

### Inferences
- **Not applicable to T4 (sm_75):**
  - bf16 tensor cores (T4 has fp16 tensor cores only; keep the fp16 casts for dots);
  - TF32 and 'tf32x3'/'bf16x3' dot modes (Ampere+);
  - TMA tensor descriptors (FLA uses them only when `IS_TMA_SUPPORTED`, i.e. Hopper-class);
  - deep `num_stages` pipelining (T4's 64 KB shared memory; FLA uses stages {1,2} off Ampere).

  If the final GPU is A100, L4 or H100, these become worth revisiting, and FLA's per-architecture configs (BV 64 on Ada, stages 2–4 on Ampere) are a starting point.
- **Credit requirement:** every FLA-derived idea needs a citation in the kernel PDFs: the qd/kd elimination via gating vn and o, recursive doubling, the blocked solve_tril merges, the scan's K-split accumulators, the decode BV=8/num_warps=1 config and in-place state. Cite as "flash-linear-attention (Yang, Zhang, Li; MIT)" plus the relevant papers (DeltaNet 2406.06484, GDN 2412.06464, GLA 2312.06635). If any code is copied rather than re-implemented, keep the MIT notice and add `fla` to requirements.txt only if it is imported.
- **Expected gains are estimates.** None of the sources report T4 numbers, so every item needs an A/B timing on Kaggle T4 with `profile_slots.py`.

### Gaps
- No source gives absolute timings for FLA's GDN kernels on T4, so the expected gains above are qualitative.
- Whether FLA's current Triton kernels even compile on sm_75 was not verified.
