# General GPU kernel-speed techniques (Roofline, FlashAttention 1/2, Triton) applied to our 5 Triton kernels on a Tesla T4

Notation used below: B = batch, T = tokens, H = 16 GDN heads, D = 128 head dim, C = 3*H*D = 6144 conv channels, K = 4 conv width, chunk = 64.
Benchmark shapes (from `gdnbench/settings.py`, local file): conv1d_prefill and gdn_prefill (B,T) = (1,4096), (4,2048), (1,16384). conv1d_decode and gdn_decode B = 1, 32, 256. gated_rmsnorm rows = 16, 4096, 65536, 262144. The score per kernel is the geometric mean of the speedups over these shapes (`gdnbench/kernel_bench.py` docstring). So the small shapes (16 rows, B=1) count exactly as much as the big ones.

All "ideal time" numbers below are my own roofline arithmetic, using the T4 figures cited in Q1. They are estimates, not measurements.

---

## Q1. Roofline: T4 ridge points, where each of our 5 kernels sits, and the theoretical maximum speedups

### Takeaway
On a T4 the ridge point is about 25 FLOP/byte for FP32 CUDA cores and about 200 FLOP/byte for FP16 tensor cores. Four of our five kernels (gated_rmsnorm, both conv1d kernels, gdn_decode) have an arithmetic intensity (AI) of about 0.6–3 FLOP/B, so they are deeply memory-bound. gated_rmsnorm (~256 GB/s) is already at or above the *measured* practical T4 bandwidth. The two conv kernels (~70% of the 320 GB/s spec) have at most ~1.1–1.4x left on their large shapes. gdn_prefill has AI ≈ 170 FLOP/B. On the FP32 FMA path it is compute-bound, with a floor of about 1.5 ms for (1,4096). It would only move near the ridge if `tl.dot` used tensor cores, which current Triton does NOT do on sm_75 (see Q5).

### Cited Findings
- Arithmetic intensity is "the number of arithmetic operations per byte of memory access". An operation is memory-bound or compute-bound depending on it. Elementwise ops and reductions (softmax, layer norm) are the standard memory-bound examples. — [FlashAttention, Dao et al. 2022, Sec 2.1](https://ar5iv.labs.arxiv.org/html/2205.14135)
- The Roofline model ties together floating-point performance, operational intensity and memory performance. It gives an upper bound on a kernel's performance as a function of its operational intensity. Section 4, "Adding Ceilings to the Model", lowers that bound when a program sits well below its roofline. — [Williams, Waterman, Patterson, UCB/EECS-2008-134](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) (from the search-result abstract; I could not read the full text, see Gaps)
- The in-core ceilings stand for a lack of instruction-level parallelism and task-level parallelism. — [Roofline model, Wikipedia summary via search](https://en.wikipedia.org/wiki/Roofline_model)
- T4 spec: 2,560 CUDA cores, 320 Turing Tensor Cores, 8.1 TFLOPS single precision, 65 TFLOPS mixed precision (FP16/FP32). Peak memory bandwidth is "up to 320 GB/s" with a 256-bit GDDR6 bus. NVIDIA's original 2018 datasheet said 300 GB/s, so the figure depends on which document version you read. — [NVIDIA T4 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf), [T4 product brief](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-product-brief.pdf) (both via search-result snippets)
- T4 microbenchmarks (Jia et al. 2019) measured:
  - 40 processors (SMs) and 1,024 threads per SM.
  - 4,096 KiB L2 (16-way, 64 B lines, ~188-cycle hit latency).
  - Global memory 220 GiB/s measured, which is 68.8% of the theoretical 320 GB/s.
  - Global latency of 616 cycles on a first access with an L2+TLB miss, and ~296 cycles on an L2 miss with a TLB hit.
  - Shared memory 3,662 GiB/s.
  - Max clock 1,590 MHz.
  - cuBLAS reached 41,616 GFLOPS FP16 and 7,174 GFLOPS FP32.
  - The 70 W power limit throttled clocks early: the card held its top clock "only for a few seconds" of a sustained run. — [Jia, Maggioni, Smith, Scarpazza, "Dissecting the NVidia Turing T4 GPU via Microbenchmarking", arXiv:1903.07486](https://ar5iv.labs.arxiv.org/html/1903.07486)

### Inferences (my roofline arithmetic)
**T4 ridge points** (ridge = peak FLOP/s ÷ peak bytes/s):
- FP32 CUDA cores, spec: 8.1e12 / 320e9 ≈ **25 FLOP/B**. Using measured numbers: 7.17e12 / 236e9 (220 GiB/s) ≈ 30 FLOP/B.
- FP16 tensor cores, spec: 65e12 / 320e9 ≈ **203 FLOP/B**. Using measured numbers: 41.6e12 / 236e9 ≈ 176 FLOP/B.
- Practical bandwidth ceiling: Jia et al. measured ~236 GB/s. Our gated_rmsnorm hits ~256 GB/s. So the *practical* roof is about 250–260 GB/s, not 320. "% of 320 GB/s" overstates the headroom.

**Placing each kernel** (bytes = compulsory DRAM traffic, L2 is cold on every call):

| Kernel | FLOP/elem | Bytes/elem | AI (FLOP/B) | Bound | Ideal time @320 GB/s (big shapes) | Headroom vs current |
|---|---|---|---|---|---|---|
| gated_rmsnorm | ~10 (square, sum, rsqrt-mul, ·w, silu ≈ exp+add+div+mul, final mul) | 6 B (x, z in; y out; bf16) | ~1.6 | memory | 65536 rows: 50.3 MB → 157 µs. 262144 rows: 201 MB → 629 µs | at 256 GB/s: ≤1.25x vs spec, ~1.0x vs measured practical peak |
| conv1d_decode | ~12 (4 FMA + silu) | 20 B per (b,c): state 4×bf16 read+write = 16 B, x 2 B, y 2 B | ~0.6 | memory | B=256: 31.5 MB → 98 µs. B=32: 3.9 MB → 12 µs. B=1: ~0.17 MB → <1 µs (latency-bound) | ~70% now → ≤1.4x vs spec, ~1.1x vs practical (B=256 only) |
| conv1d_prefill | ~12 | 4 B (x in, y out, bf16) | ~3 | memory | (1,4096) and (4,2048): 100.7 MB → 315 µs. (1,16384): 403 MB → 1.26 ms | 0.45 ms now (≈224 GB/s) → ≤1.43x vs spec, ~1.15x vs practical (~0.39 ms) |
| gdn_decode | ~7 per state element (decay, kᵀS, rank-1 update, qᵀS) | 8 B per state element (fp32 read+write) | ~0.9 | memory | B=256: 537 MB → 1.68 ms. B=32: 67 MB → 210 µs. B=1: 2.1 MB → 6.6 µs (latency-/parallelism-bound) | unknown % of peak; measure GB/s per shape |
| gdn_prefill | ≈183 kFLOP per token per head (below) | compulsory ≈69 MB for (1,4096) | ≈170–175 | **compute** on FP32 path. Near the ridge only on tensor cores | FP32: 12.0 GFLOP / 8.1 TF = **1.48 ms floor** (1,4096). TC: 12.0 G / 65 T = 0.19 ms vs memory 0.22 ms | depends on Triton/GPU, see below |

**gdn_prefill FLOP count** per (head, 64-token chunk), D = 128:
- K·Kᵀ: 1.05 M FLOP. Q·Kᵀ: 1.05 M FLOP.
- 64×64 triangular inverse: ≈0.17 M FLOP.
- W = T·K and U = T·V: 1.05 M FLOP each.
- Scan: W·S and Kdᵀ·Vnew: 2.1 M FLOP each.
- Out: Qd·S 2.1 M FLOP, plus attn·Vnew 1.05 M FLOP.
- Total ≈ **11.7 MFLOP per chunk-head**, which is ≈183 kFLOP per token per head.
- (1,4096) has 1,024 chunk-heads, so ≈12.0 GFLOP. (4,2048) is the same, 12.0 GFLOP. (1,16384) is 48 GFLOP, so the FP32 floor is ≈5.9 ms.

**gdn_prefill compulsory bytes** for (1,4096):
- qkv in: 4096·6144·2 B = 50.3 MB.
- o out: 4096·2048·2 B = 16.8 MB.
- a, b: about 0.26 MB.
- Final state: 1 MB.
- Total ≈69 MB, so AI ≈ 12.0e9 / 69e6 ≈ 174 FLOP/B.

**Intermediate HBM traffic in our 4-kernel design** (rough estimate from what `solution.py` stores in fp16):
- w, kd, qd, vn (+u): about 16.8 MB each, written and read back.
- attn: 64×64 fp16 per chunk-head ≈ 8.4 MB.
- Per-chunk states hs: 1,024 × 128×128 at ≥2 B ≈ 33.5 MB.
- Total about 200–250 MB of extra traffic, which is ≈0.6–0.8 ms at 320 GB/s. That is not negligible next to the 1.48 ms compute floor.

**Sequential-scan floor:**
- Total scan work is 2 dots × 2.1 MFLOP × 1,024 chunk-heads ≈ 4.3 GFLOP, which is ≥0.53 ms at full-GPU FP32 peak.
- That floor assumes all 40 SMs are busy. With 64 CTAs (B=1, BV=32), each CTA's serial chain is 64 chunks × 2 × 2·64·128·32 FLOP ≈ 67 MFLOP. One SM peaks at 8.1 TF / 40 ≈ 202 GFLOP/s, so a CTA needs ≥0.33 ms even alone on its SM. 64 CTAs on 40 SMs takes 2 "rounds", so the scan alone has a floor of ≈0.66 ms at peak FMA rate. The scan is bounded by parallelism and latency, not by total FLOPs.

**Ceilings below the roof** (memory-bound kernels):
- "Unit-stride" means coalesced, vectorized 128-bit accesses.
- "Prefetching" means enough bytes in flight (see Q6), and hand-prefetching the next chunk in loops, because Triton's pipeliner is off on sm_75 (Q5).
- "Memory affinity" (NUMA) has no direct GPU analogue. The closest is L2 locality, which only matters for conv1d_prefill's 3-row halo.
- The compute ceilings (ILP, FMA balance) only matter for gdn_prefill on the FMA path.
- Throttling: T4 sustained clocks drop under the 70 W limit. So compute-bound gdn_prefill timings will sit below the 8.1 TF roof and vary from run to run.

### Gaps
- I could not retrieve readable text of the Roofline paper (the people.eecs PDF returned 401, and the TR PDF was a compressed binary stream). Its specific ceiling list is quoted from memory, not verified here. That list is: computational ceilings "improve ILP / apply SIMD", "balance floating-point operation mix"; memory ceilings "unit-stride accesses", "memory affinity", "software prefetching". Re-check against https://escholarship.org/content/qt78h8v7mr/qt78h8v7mr.pdf.
- The FLOP counts per element and the intermediate-traffic sizes are my estimates. Measure them with Nsight Compute (dram__bytes) on Kaggle to confirm.
- The current % of peak for gdn_decode at each B, and the small-shape times for all kernels, were not given. These numbers decide where the geomean can still move.

---

## Q2. FlashAttention (IO-aware tiling, fusion, recomputation): what applies to gdn_prefill's intra-chunk attention and to fusing our kernels

### Takeaway
FlashAttention's core problem was an N×N attention matrix that cannot fit in SRAM. We do not have that problem: our "attention" is a 64×64 tile per chunk, which already fits on-chip, and there is no softmax, so online-softmax does not apply. Two ideas do transfer. The first is **kernel fusion**: stop round-tripping intermediates (attn, w, u, kd, qd, vn, hs) through HBM. The second is **recompute instead of store**. But on T4's FP32 FMA path, FLOPs are the bottleneck, so recomputation mostly *loses* there. It wins on tensor-core GPUs.

### Cited Findings
- FlashAttention is IO-aware: it "uses tiling to reduce the number of memory reads/writes" between GPU HBM and on-chip SRAM. — [Dao et al. 2022, abstract](https://arxiv.org/abs/2205.14135)
- On an A100, HBM is 1.5–2.0 TB/s. On-chip SRAM is 192 KB per SM × 108 SMs at about 19 TB/s, "an order of magnitude faster than HBM but many orders of magnitude smaller". — [FlashAttention Sec 2.1](https://ar5iv.labs.arxiv.org/html/2205.14135)
- Kernel fusion is "the most common approach to accelerate memory-bound operations". Training still has to write intermediates to HBM for the backward pass, which limits naive fusion. — [FlashAttention Sec 2.1](https://ar5iv.labs.arxiv.org/html/2205.14135)
- Recomputation: storing O and the softmax statistics lets the attention matrix be recomputed on-chip in the backward pass. "Even with more FLOPs, our recomputation speeds up the backward pass due to reduced HBM accesses". On GPT-2 medium at seq 1024 on an A100: 66.6 vs 75.2 GFLOPs, HBM R/W 40.3 GB vs 4.4 GB, runtime 41.7 ms vs 7.3 ms. — [FlashAttention Fig 2](https://ar5iv.labs.arxiv.org/html/2205.14135)
- IO complexity: Θ(N²d²M⁻¹) HBM accesses vs Θ(Nd + N²) for standard attention (M = SRAM size), "up to 9× fewer". Block sizes are B_c = ⌈M/4d⌉ and B_r = min(⌈M/4d⌉, d). — [FlashAttention Thm 2 / Alg 1](https://ar5iv.labs.arxiv.org/html/2205.14135)
- Reported speedups: 15% end-to-end on BERT-large (seq 512) vs the MLPerf 1.1 record, 3× on GPT-2 (seq 1K), 2.4× on long-range arena. — [Dao et al. 2022, abstract](https://arxiv.org/abs/2205.14135)
- Our current gdn_prefill writes w, qd, kd (and attn) to HBM as fp16 between kernels (inv → prep → scan → out). — local file `my_submission/solution.py` (stores at lines ~231–234, 297–300)

### Inferences
- **IO-aware tiling of the attention matrix does not apply.** Within a chunk the matrix is 64×64 (8 KB fp16), so there is nothing to tile. The chunked delta rule already plays the role that tiling plays in FA. The FA block-size formula (B_c = ⌈M/4d⌉) suggests that, with T4's 64 KB of shared memory per block and d = 128, a block of about 32 rows is the natural on-chip tile. That is consistent with our 64-row chunks needing to be split (e.g. our 2×32 halves).
- **Online softmax does not apply**: GDN is linear attention with no softmax normalizer.
- **Fusion does apply, and these candidates keep parallelism intact:**
  1. Fuse *inv + prep* into one chunk-parallel kernel. One CTA per (chunk, head) loads q, k, v, g, β once, builds A = KKᵀ⊙mask, inverts it, then emits w, u, qd, kd. This saves re-reading qkv (50 MB → read once) and the T-matrix round-trip. Risk: register/smem pressure from 64×128 tiles plus a 64×64 matrix on T4's 64 KB smem and 255 regs/thread. This is the FA2 "past a certain block size, register spilling causes significant slowdown" problem (Q3).
  2. Do **not** naively fuse *out* into the *scan*. That would remove the hs round-trip (~33.5 MB × 2) but add ~3.15 MFLOP per chunk-head (Qd·S + attn·Vnew) to the *serial* critical path, about +75% serial work. That is the wrong trade when the scan is parallelism-bound at B=1 (Q3). FA2's lesson, "keep what can be parallel over the sequence in parallel kernels", argues for a separate out kernel. (This mirrors flash-linear-attention's separate chunk_fwd_h / chunk_fwd_o kernels; that design is not verified here.)
  3. Fuse the q/k L2-norm, gate (g = −exp(A_log)·softplus(a+dt_bias)), β = sigmoid(b), and the cumulative sum into the first chunk kernel. This is probably already done in our inv kernel, which reads qkv, a, b, A_log, dt_bias.
- **Recompute vs store, decided with roofline arithmetic:**
  - Recomputing attn = (Qd·Kdᵀ ⊙ causal decay mask) in the out kernel instead of reading it saves ≈16.8 MB of traffic (≈50 µs at 320 GB/s). It costs 1.05 MFLOP × 1,024 ≈ 1.07 GFLOP (≈0.13 ms at FP32 peak). **On T4's FMA path: store wins. On a tensor-core GPU (~65 TF or more): recompute wins.**
  - Same logic for hs (per-chunk states). Storing costs ~67 MB of traffic. Recomputing would need a second scan, which is out of the question.
  - Storing intermediates as fp16 instead of fp32 halves their traffic, and the tolerance allows it (1.5e-2 rel-L2 on o).
- **Fusion across slots** (conv1d → gdn, gdn → gated_rmsnorm) is not possible in Part 1, because each slot is timed separately. It is the main FA-style lever in the Part 2 backbone.

### Gaps
- FA1's Appendix E has no T4/Turing results in the portion I read. I found no FA paper data for Turing.
- I could not confirm the exact current fp16/fp32 dtypes of u, vn and hs in our kernels from the lines inspected. The traffic estimate above assumes ≥2 B per element.

---

## Q3. FlashAttention-2: fewer non-matmul FLOPs, parallelizing over sequence, warp work partitioning, occupancy

### Takeaway
FA2's big lessons are: (a) give the GPU at least ~1 CTA per SM, ideally several, by parallelizing over sequence; (b) partition work so warps don't communicate through shared memory; (c) avoid block sizes that spill registers. For us, (a) is the scan's main problem. B=1 gives only 16·128/BV CTAs (64 at BV=32 on 40 SMs, which means ~80% wave efficiency), and the recurrence cannot be split over chunks without extra FLOPs. FA2's "non-matmul FLOPs are 16× more expensive" argument does *not* hold on T4 with current Triton, because our dots also run on the FMA units.

### Cited Findings
- On an A100 there are "312 TFLOPs/s of FP16/BF16 matmul, but only 19.5 TFLOPs/s of non-matmul FP32", so "each non-matmul FLOP is 16× more expensive than a matmul FLOP". The fix: don't rescale both terms of the output update every iteration. Keep an unscaled output and rescale once at the end. Store only the logsumexp L = m + log(ℓ). — [FlashAttention-2, Dao 2023, Sec 3.1](https://ar5iv.labs.arxiv.org/html/2307.08691)
- Parallelism: FA1 used one thread block per (batch, head). "This scheduling is efficient when this number is large (say ≥80)", with 108 SMs on an A100. Long sequences mean small batch × heads and an under-used GPU. FA2 additionally parallelizes the forward pass over sequence-length row blocks, which need no inter-block communication. — [FlashAttention-2 Sec 3.2](https://ar5iv.labs.arxiv.org/html/2307.08691)
- Warp partitioning: FA1 split K and V across 4 warps ("split-K"). The warps then had to write partial results to shared memory, synchronize and sum them. FA2 instead splits Q across warps with K/V visible to all, so no inter-warp communication is needed. — [FlashAttention-2 Sec 3.3](https://ar5iv.labs.arxiv.org/html/2307.08691)
- Block sizes: typically {64,128}×{64,128}, "essentially only 4 choices". Larger blocks cut shared-memory traffic but use more registers and smem: "Past a certain block size, register spilling causes significant slowdown". — [FlashAttention-2 Sec 3.3](https://ar5iv.labs.arxiv.org/html/2307.08691)
- FA2 gets about 2× over FA1, reaching 50–73% of theoretical max FLOPs/s on an A100 (FA1 reached 25–40%), and up to 225 TFLOPs/s per A100 end-to-end. — [FlashAttention-2 abstract](https://arxiv.org/abs/2307.08691)
- Turing has a maximum of 32 concurrent warps per SM (vs 64 on Volta), 16 thread blocks per SM, 64K 32-bit registers per SM, and at most 255 registers per thread. — [NVIDIA Turing Tuning Guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html)
- Our scan grid is (B·H, D/BV) and our decode grid is (B·H, D/BV). Autotuned BV is {16,32,64} for the scan and {8,16,32,64} for decode. — local `my_submission/solution.py` (lines ~304, 401, 414, 461)

### Inferences
- **The "≥80 blocks for 108 SMs" rule scaled to T4's 40 SMs** means roughly ≥30–40 CTAs just to fill the GPU once, and several waves to balance it. CTA counts per BV:

  | Kernel/shape | BV=8 | 16 | 32 | 64 |
  |---|---|---|---|---|
  | scan or decode, B=1 (B·H=16) | 256 | 128 | 64 | 32 (8 SMs idle) |
  | scan, B=4 (64) | 1024 | 512 | 256 | 128 |
  | decode, B=32 (512) | 8192 | 4096 | 2048 | 1024 |

  64 CTAs on 40 SMs leaves the second "round" only 24/40 full, so ≈80% efficiency for a serial kernel where every CTA does equal work. 128 CTAs → 3.2 rounds → 80%. 256 → 6.4 → 91%. If 2 CTAs fit per SM, think in "slots" (80 slots): 64 CTAs then leave 16 SMs with half the load of the others.
- **Ways to get more scan parallelism** (FA2's sequence-parallel idea), in order of practicality:
  1. Smaller BV. V-columns of S are exactly independent: vn[:,j] depends only on S[:,j]. But BV < 16 makes dots tiny and inefficient.
  2. Move every non-state-dependent op out of the serial loop into chunk-parallel kernels. This is already done in v5 (prep computes w, u; out computes o). It is the right application of FA2's idea.
  3. A two-level (segmented) scan. The chunk recurrence is affine in S: S_{c+1} = (γ_c·I − Kdᵀ W) S_c + Kdᵀ U, with a 128×128 transition matrix. You could split T into P segments, scan each from S = 0 in parallel, carry the transition product, and fix up. That costs roughly 2× the FLOPs (128³-sized matrix products), so on T4's FMA path it is unlikely to pay off. It might for B=1, T=16384 on a tensor-core GPU. (My derivation; I found no source in this pass.)
  4. Splitting the K-rows of S across CTAs is not possible without a cross-CTA reduction every chunk (W·S sums over K).
- **Split-Q vs split-K analogue in Triton:** `tl.dot` partitions the *output* tile [M,N] across warps (split-Q-like), so dots need no cross-warp reduction. But an explicit `tl.sum(..., axis=k)` over an axis that spans several warps *does* reduce through shared memory with a barrier. This is the FA1 split-K cost. Where it shows up:
  - **gdn_decode**: kv = Sᵀk and o = Sᵀq are reductions over the 128 K-rows. Algebraic trick: o = S_newᵀ q = γ·S_oldᵀ q + (k·q)·δ. Both reductions can then be taken from the *loaded* S_old in one pass, instead of reducing again after the update. That shortens the dependent chain load → reduce → update → reduce → store to load → (2 reductions in parallel) → update+store. It is exact algebra in fp32, so it should stay well within the 1e-3 state tolerance, but verify. Check whether the current kernel already does this.
  - **gated_rmsnorm**: the row sum over 128 elements should stay inside one warp (shuffles only). That happens when ROWS ≥ ~num_warps × rows-per-warp. Triton picks the layout, so check the TTGIR/PTX for `bar.sync` in the reduction.
- **Non-matmul FLOPs (FA2 §3.1)**: on T4 with Triton ≥3.3, our `tl.dot`s fall back to FMA (Q5). Matmul and non-matmul FLOPs then cost the same FP32 units, and the 16× argument disappears. Matmul FLOPs (~11.7 MFLOP per chunk-head) dominate the elementwise work (exp of gate cumsums, 64×64 decay masks, β scaling: ~0.1 MFLOP), so cutting elementwise work buys little on T4. On Ampere+/Hopper, where dots use tensor cores, it matters again. Good practice there: fold β and exp(g) into k/v before the dot (already done in prep), and compute each exp once per chunk, not per mask element.
- **Register spills** (observed in our scan/inv kernels): at 255 regs/thread max, a [128, BV=32] fp32 state = 4,096 values. Over 4 warps (128 threads) that is 32 regs/thread just for S, plus the [64,128] W/Kd operand tiles. FA2's remedy is to bound the block size. Our v4 "split-state" (S1, S2 halves) and K-sliced dots are exactly this. To check full occupancy: 64K regs ÷ (threads per SM) ≤ 64 regs/thread at 1,024 threads/SM (32 warps).

### Gaps
- I did not find FA2 data for Turing/T4. FA2's official CUDA kernels target Ampere+. That is general knowledge, not verified in this pass.
- I did not verify how Triton's FMA-path dot layout distributes warps for our shapes, or whether `tl.sum` over the K axis in gdn_decode goes through shared memory. Inspect `kernel.asm['ttgir']` / `['ptx']` on Kaggle.

---

## Q4. Triton paper and compiler: tile-level IR, auto-tuning, coalescing and shared memory, and what that implies for BLOCK / num_warps / num_stages

### Takeaway
Triton programs are "blocked programs, scalar threads". The compiler, not us, decides the thread layout, coalescing, vectorization, shared-memory allocation, tensor-core instruction selection and async-copy pipelining. So our real knobs are the *tile shape* (constexpr BLOCK sizes), *num_warps*, *num_stages* (Ampere+ only) and the data layout we hand it. On sm_75, num_stages is ignored, so drop it from autotune spaces.

### Cited Findings
- Triton's model is "Blocked Program, Scalar Threads" (vs CUDA's "Scalar Program, Blocked Threads"): "programs – rather than threads – are blocked". The compiler automatically does "automatic coalescing, thread swizzling, pre-fetching, automatic vectorization" plus "tensor core-aware instruction selection, shared memory allocation/synchronization, asynchronous copy scheduling". — [Triton docs, Introduction](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html)
- In current Triton (main), `make_ttgir` adds the software-pipelining passes (`add_assign_latencies`, `add_schedule_loops`, `add_pipeline(pm, opt.num_stages, ...)`) only `if capability // 10 in [8, 9]` (Ampere/Ada/Hopper) or `capability // 10 >= 10` (Blackwell). All other GPUs (including sm_75) take the `else` branch, which runs only LICM. The dot-operand optimization gets `capability >= 80` (False on T4), and the Ampere prefetch pass runs only `if capability // 10 == 8`. Defaults: `num_warps = 4`, `num_stages = 3`. — [triton-lang/triton main, third_party/nvidia/backend/compiler.py](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/compiler.py)
- Triton 3.2.x also gates `add_pipeline(pm, opt.num_stages)` behind `if capability // 10 >= 8`. — [triton release/3.2.x compiler.py](https://github.com/triton-lang/triton/blob/release/3.2.x/third_party/nvidia/backend/compiler.py)
- `tl.load` exposes `cache_modifier` (".ca" cache at all levels, ".cg" cache in L2 and below but not L1, ".cv" don't cache and fetch again), `eviction_policy` ("changes eviction policy in NVIDIA PTX") and `volatile`. — [triton.language.load docs](https://triton-lang.org/main/python-api/generated/triton.language.load.html)
- Our autotune spaces include `num_stages` ∈ {1,2} for the gdn_prefill scan and out kernels. — local `my_submission/solution.py` (~lines 304, 348)

### Inferences
- **num_stages on T4 is a no-op** (the pipeliner never runs for sm_75). Including s ∈ {1,2} just doubles autotune time without changing the code. Keep it only if the final GPU is Ampere+, where num_stages = 2–4 for loops with loads (the scan over chunks, any K-loop) is a real lever.
- **Hand-written prefetch replaces the pipeliner on T4.** This is the Roofline "software prefetching" ceiling. In the scan loop, issue the `tl.load`s for chunk c+1's W/U/Kd tiles before the dots for chunk c, so their HBM latency (~300–600 cycles, see Q1) overlaps compute. Cost: one more set of tiles live in registers, which makes spill risk worse. Measure it.
- **Coalescing and vectorization are automatic but depend on what the compiler can prove.** The innermost (fastest) tile dim must be contiguous in memory, with a constexpr power-of-2 size, and pointers/strides should be 16-byte aligned. In practice: keep D = 128 and C-tiles as the last tile axis, and pass sizes as `tl.constexpr` when they are fixed (H, D, K). Triton specializes integer arguments divisible by 16, which is how it proves alignment. That is general Triton behaviour I did not re-verify here.
- **Choosing tile sizes:**
  - Memory-bound kernels: pick BLOCK so each CTA moves ≥ a few KB, and so the grid has ≥ ~4–8 CTAs per SM (Q6).
  - gdn_prefill: pick tiles so (a) registers ≤ ~128/thread to avoid spills, (b) smem ≤ 64 KB/block on T4, and (c) the CTA count is ≥ 40.
  - The autotuner can only pick among the configs we list, so include configs that make enough CTAs for the B=1 shapes.
- **The Triton paper itself** (MAPL 2019) introduced Triton-C, Triton-IR and tile-level passes (hierarchical tiling, coalescing, shared-memory allocation and synchronization) plus auto-tuning over tile-size ranges. I could not read the PDF text in this session (see Gaps), so this summary is from memory and the docs above.

### Gaps
- **The MAPL 2019 PDF** downloaded but could not be text-extracted here (no PDF tooling). The paper-specific claims (exact pass names, auto-tuner design, cuBLAS comparisons) are **unverified**.
- Whether Triton's autotuner (`do_bench`) flushes L2 between trials like our benchmark does was not verified. If it doesn't, the autotuner may pick configs that win with a warm L2 but lose with a cold one (e.g. our 4096-row rmsnorm case is 3.1 MB < 4 MB L2).

---

## Q5. Triton on T4 specifically: does `tl.dot` use tensor cores on sm_75? Does num_stages / cp.async work?

### Takeaway
**No and no, in Triton ≥ 3.3.** For compute capability < 80, the `BlockedToMMA` pattern refuses with the remark "Dot op using MMA for compute capability 75 has been deprecated. It falls back to the FMA path." So every `tl.dot` in our gdn_prefill runs on FP32 CUDA cores (8.1 TF peak), not tensor cores (65 TF). In Triton 3.2 and earlier, sm_75 selected MMA v2. The software pipeliner (`num_stages`, cp.async) is gated to capability ≥ 80 in every version checked. **Kaggle's Triton version therefore decides whether gdn_prefill is compute-bound (≥3.3) or near the ridge (≤3.2)**, and whether our fp16 casts buy any speed at all.

### Cited Findings
- Triton main, `AccelerateMatmul.cpp`, `BlockedToMMA::matchAndRewrite`: `if (computeCapability < 70) return failure(); if (computeCapability < 80) { dotOp.emitRemark() << "Dot op using MMA for compute capability " << computeCapability << " has been deprecated. It falls back to the FMA path."; return failure(); }`. — [triton main AccelerateMatmul.cpp](https://github.com/triton-lang/triton/blob/main/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp)
- The same "< 80 … falls back to the FMA path" check is present in release/3.3.x, 3.4.x and 3.5.x, and **absent in release/3.1.x and 3.2.x** (I grepped each branch's source). — [release/3.3.x AccelerateMatmul.cpp](https://github.com/triton-lang/triton/blob/release/3.3.x/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp), [release/3.2.x AccelerateMatmul.cpp](https://github.com/triton-lang/triton/blob/release/3.2.x/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp)
- In release/3.2.x, `getMMAVersionSafe` selects `versionsSupported = {2}` for 75 ≤ cc < 90, so on T4 the dot was eligible for MMA v2 if `supportMMA` accepted the operand types. — [release/3.2.x AccelerateMatmul.cpp](https://github.com/triton-lang/triton/blob/release/3.2.x/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp)
- `supportMMA(Value, version)` accepts FP8, f16 and bf16 for any version, and f32 (as TF32) and int8 for version ≥ 2, with **no compute-capability check**. A dot with both operands f32 needs input precision TF32 to qualify. — [triton main lib/Analysis/Utility.cpp](https://github.com/triton-lang/triton/blob/main/lib/Analysis/Utility.cpp)
- The pipeliner (num_stages) runs only for capability // 10 ∈ {8, 9} or ≥ 10 on main, and ≥ 8 on 3.2.x. sm_75 never runs it. — [compiler.py main](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/compiler.py), [compiler.py 3.2.x](https://github.com/triton-lang/triton/blob/release/3.2.x/third_party/nvidia/backend/compiler.py)
- Turing tensor cores take FP16 A/B inputs with FP16 or FP32 accumulators, plus 8/4/1-bit integer modes. No BF16 is listed. — [Turing Tuning Guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html)
- An XLA issue reports that T4 has neither vector nor tensor-core support for BF16, so BF16 matmuls are emulated and slower than F32. — [openxla/xla#12429](https://www.github.com/openxla/xla/issues/12429) (via search snippet)
- A TileLang PR for Turing (sm_75) keeps FP16 GEMMs on `mma.sync` and routes dtype combinations without a native Turing MMA path to an FMA fallback. — [tile-ai/tilelang PR #2811](https://github.com/tile-ai/tilelang/pull/2811) (via search snippet)

### Inferences
- **The first action is to check.** On Kaggle, print `triton.__version__`, then grep a compiled kernel's PTX for `mma.sync`: `gdn_prefill_scan_kernel.cache` / `compiled.asm['ptx']`. Setting `MLIR_ENABLE_REMARK=1` in the *notebook* (not in the submission) prints the deprecation remark. Recent PyTorch builds bundle Triton ≥ 3.3, so Kaggle's current image very likely takes the FMA path. That is unverified.
- **If FMA path (Triton ≥ 3.3):**
  - The `.to(tl.float16)` casts before dots (scan lines ~330–341, inv, prep) give **no tensor-core speedup**. They only cost conversion instructions and precision.
  - Consider fp32 operands with `input_precision="ieee"`, which is more accurate and possibly no slower. Measure it.
  - fp16 *storage* of intermediates is still useful for halving HBM traffic.
  - gdn_prefill is compute-bound at ≥ 1.48 ms for (1,4096) (Q1). Speedups come from cutting FLOPs (avoid recomputation; skip zero blocks of the triangular 64×64 matrices, i.e. the sliced q/k dots already in v4), from better FMA efficiency (avoid spills), and from parallelism (Q3).
  - Writing the dots as explicit broadcast-multiply-sum, `tl.sum(a[:, :, None] * b[None, :, :], 1)`, gives finer control on the FMA path. Whether it beats Triton's FMA dot lowering is untested.
- **If MMA v2 path (Triton ≤ 3.2, or an Ampere+ final GPU):**
  - fp16 operands are right on T4. bf16 operands are not natively supported by Turing tensor cores (per the Turing guide and the XLA issue), so keep casting to **fp16**, not bf16, on T4.
  - On Ampere+ bf16 MMA is native, so you can drop the casts' overflow worries.
  - gdn_prefill moves to AI ≈ ridge (~170 vs ~200 FLOP/B), and the FA-style fusion and recompute ideas (Q2) and the FA2 non-matmul-FLOP reduction (Q3) become the main levers.
- **cp.async / num_stages:** never active on T4 (the pipeliner is not run). Hand-prefetch instead (Q4). On Ampere+ autotune num_stages ∈ {2,3,4}. On Hopper the compiler can also use TMA (the TMA lowering pass is gated at capability // 10 ≥ 9) and MMA v3/wgmma (`versionsSupported = {3, 2}` for cc 90).
- Could hand-written CUDA/PTX get tensor cores on T4 for gdn_prefill? Turing does have FP16 `mma.sync`/WMMA (Turing guide). Writing a CUDA C++ chunk kernel (allowed per CLAUDE.md "only if needed") could in principle reach up to ~8× more dot throughput than the FMA path. That is a big effort and a risk, and only matters if the final GPU is a T4.

### Gaps
- I could not fetch the PTX ISA "Target ISA notes" text for `mma.m16n8k8` (f16 on sm_75?) and the bf16 shapes / `cp.async` (sm_80?). The claim "Turing mma.sync supports f16 m16n8k8, bf16/cp.async need sm_80" is from secondary sources and memory, not a primary quote.
- I did not verify what Triton 3.2 actually emitted for a **bf16** dot on sm_75 (an error, an FMA fallback, or conversion). It is moot if Kaggle runs ≥ 3.3.
- Kaggle's exact torch/Triton versions as of Dec 2026 are unknown. Check them in the notebook.

---

## Q6. Memory-bound tips for the small kernels: vectorized loads, bytes in flight (Little's law), eviction hints, persistent kernels, partial waves

### Takeaway
For the four memory-bound kernels, the remaining wins are mostly at the **small shapes** (rmsnorm 16 and 4096 rows, decode B=1/32). There, time is set by DRAM latency and how many SMs get work, not by bandwidth. At the big shapes we are at 70–100% of the practical roof. The concrete levers:
- Enough CTAs to cover all 40 SMs.
- Every load issued up front (one latency round-trip).
- 128-bit accesses.
- For conv1d_prefill, reading each input row exactly once (a sliding window) instead of relying on L2 for the 3-row halo.

### Cited Findings
- T4 latencies: global memory ~616 cycles (L2 + TLB miss), ~296 cycles (L2 miss, TLB hit), L2 hit ~188 cycles, at 1,590 MHz max clock. Measured DRAM bandwidth is 220 GiB/s (68.8% of theoretical). 4 MiB L2 with 64 B lines. — [Jia et al., arXiv:1903.07486](https://ar5iv.labs.arxiv.org/html/1903.07486)
- Turing: at most 32 warps (1,024 threads) and 16 blocks per SM, and 64K registers per SM. Shared memory: 64 KB per SM, the static limit is 48 KB per block, dynamic allocations > 48 KB need an opt-in. L1/shared is a unified 96 KB (64 KB smem + 32 KB L1, or 32 + 64). — [Turing Tuning Guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html)
- `tl.load`/`tl.store` expose `cache_modifier` and `eviction_policy`. The Triton docs page does not list the policy values. — [tl.load docs](https://triton-lang.org/main/python-api/generated/triton.language.load.html)
- The Triton compiler does automatic coalescing and vectorization. — [Triton docs, Introduction](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html)
- The benchmark scores the geometric mean of per-shape speedups. — local `gdnbench/kernel_bench.py` docstring
- The conv_state is [B, C, K] in the input dtype (bf16) and is shifted in place. — local `gdnbench/reference.py` `conv1d_decode`

### Inferences
- **Little's law** (bytes in flight = bandwidth × latency):
  - 320 GB/s × ~296 cycles / 1.59 GHz (≈186 ns) ≈ **60 KB in flight GPU-wide ≈ 1.5 KB per SM** at unloaded latency.
  - Loaded latency is several times higher, so target ≥ 6–12 KB in flight per SM.
  - With 128-bit loads one warp-instruction moves 512 B, so that means ≥ 12–24 warp-loads outstanding per SM. In practice: ≥ 16–32 resident warps per SM (≤ 64 regs/thread for full occupancy), each issuing all of its loads before any math. Triton tile loads issue together, so prefer one big tile load over a loop of small dependent loads.
- **Partial waves / CTA counts** (40 SMs; aim for ≥ 40 CTAs at the small shapes, or a multiple of 40·k for even shapes):
  - **conv1d_decode, B=1**: grid = (1, C/BLOCK). BLOCK = 1024 → 6 CTAs (34 SMs idle). BLOCK = 128 → 48. BLOCK = 64 → 96. Make sure the autotuner can pick small BLOCK for B=1 (key=["B"] already does). Same idea for B=32.
  - **gdn_decode, B=1**: BV = 8/16 → 256/128 CTAs. Each CTA reads 4–8 KB of state, which suits latency hiding. BV = 64 → only 32 CTAs.
  - **gated_rmsnorm, 16 rows**: one CTA is unavoidable for 12 KB. Here the cost is one DRAM round-trip plus the reduction. Issue x, z and w loads together, and don't pick num_warps larger than the data needs. **4096 rows** (3.1 MB): ROWS = 32 gives 128 CTAs = 3.2 waves. ROWS = 16 gives 256 CTAs, which is better balanced. Let autotune decide with cold L2 (see the Q4 gap).
- **128-bit vectorization:**
  - rmsnorm rows (128 bf16 = 256 B contiguous) and conv prefill (C contiguous) vectorize naturally when the tile's last dim is contiguous and ≥ 8 elements per thread.
  - **conv1d_decode's [B,C,4] bf16 state is 8 B per channel.** A [BLOCK, 4] tile may compile to 64-bit accesses. Loading it as a flat contiguous 1-D block of BLOCK·4 elements is fully coalesced and lets the compiler use 128-bit accesses.
  - A trick worth testing: treat each channel's 4×bf16 state as one 64-bit word (pointer bitcast to int64). The in-place shift is then `new = (old >> 16) | (x_bits << 48)` (little-endian: element 0 is the low 16 bits). That is bit-exact, so it satisfies the "conv state must match exactly" rule. Unpack the 4 values for the FMA via bitcast. (Unverified idea.)
- **conv1d_prefill: read each x once.**
  - Today each [BLOCK_T, BLOCK_C] tile re-reads 3 halo rows, i.e. 3/BLOCK_T extra (≈9% at BLOCK_T = 32), and the 4 shifted loads lean on L1/L2 hits.
  - Alternative: a "persistent-in-T" CTA owns a C-slice and loops over T, keeping x[t-1], x[t-2], x[t-3] in registers as [BLOCK_C] vectors (a sliding window). It reads each element exactly once and writes y once.
  - It needs enough CTAs: C/BLOCK_C × B × (T-segments). E.g. BLOCK_C = 256 → 24 per B·segment, so split T into a few segments, each with its own 3-row halo, to get ≥ 160 CTAs.
  - Expected gain: from ~224 GB/s toward the ~250–256 GB/s practical roof, i.e. **≤ ~1.15x**.
- **Eviction / cache hints:**
  - The benchmark flushes L2 before each call, and every kernel here streams its data once, so `evict_first` / `.cg` will usually do little.
  - Possible small uses: `evict_first`/`.cs`-style streaming on y stores in conv1d_prefill and rmsnorm, so they don't evict the halo or x lines still needed. `evict_last` on the conv weights / rmsnorm w (re-read by every CTA, but tiny).
  - Whether L2 eviction-priority PTX hints have any effect on sm_75 is unverified (see Gaps). Treat these as try-and-measure, expecting ≤ a few %.
- **Persistent kernels:** launch overhead is excluded by the benchmark's spin kernel, so persistence only helps by (a) removing the tail of a partial last wave and (b) amortizing per-CTA setup (loading conv weights or rmsnorm w once). It is useful for conv1d_prefill (the sliding window above). It is not needed for rmsnorm or decode.
- **Per-kernel summary (applies / doesn't apply):**
  - **gated_rmsnorm** (≈ at the practical roof at large N): *Applies:* a small-N latency path (issue all loads first, an intra-warp reduction layout), autotune checked with cold L2, w loaded once per CTA with `evict_last`. *Doesn't apply:* FA tiling/recompute (nothing to reuse), tensor cores, num_stages (the T4 pipeliner is off), more fusion (z/x already fused; fusing with other slots isn't allowed in Part 1). Expected: ≤ 1.05–1.1x on large shapes, maybe more at 16/4096 rows.
  - **conv1d_decode** (70% of spec at B=256): *Applies:* the flat 1-D/64-bit-word state access (128-bit vectors), small BLOCK at B=1/32 (≥ 40 CTAs), loads issued up front. *Doesn't apply:* tiling/fusion/tensor cores. Expected: ≤ 1.1–1.4x at B=256, plus latency gains at B=1/32.
  - **conv1d_prefill** (≈224 GB/s): *Applies:* sliding-window persistent-in-T (read once), 128-bit along C, streaming-store hints, CTA count ≥ 160. *Doesn't apply:* tensor cores, recompute. Expected ≤ 1.15x (practical), ≤ 1.43x (spec).
  - **gdn_decode** (memory-bound, fp32 state 128 KB per head, read + write): *Applies:* the fused-reduction algebra (o from S_old), BV chosen for ≥ 128 CTAs at B=1, Little's-law occupancy, no cross-warp smem reductions where avoidable. *Doesn't apply:* reducing state bytes (the fp32 state is the benchmark's input/output dtype and its tolerance is 1e-3), tensor cores (matrix-vector work, AI < 1), FA tiling. Expected: whatever gap separates the current GB/s from ~250 GB/s at B=256. Measure first.
  - **gdn_prefill** (compute-bound on the T4 FMA path): *Applies:* FA fusion of inv+prep (chunk-parallel), fp16 storage of intermediates, store-not-recompute on T4, FA2-style "keep parallel work out of the serial scan", more scan CTAs (smaller BV, or 2 CTAs/SM via lower register use), hand-prefetch of the next chunk in the scan, fewer spills (bounded tiles), and dropping useless fp16 casts if on the FMA path. *Doesn't apply on T4:* tensor-core-specific ideas (FA2's non-matmul-FLOP reduction, recomputation trading FLOPs for bytes), num_stages/cp.async, online softmax, the FA N×N tiling theorem. These change on Ampere+/Hopper (tensor cores, cp.async, TMA).

### Gaps
- I did not verify whether PTX L2 eviction-priority hints (`evict_first`/`evict_last`) are honored on sm_75 or need sm_80+. Test empirically.
- I did not measure loaded DRAM latency on T4 (Jia et al. give unloaded latencies), so the "bytes in flight" target is approximate.
- The register count per thread of our compiled kernels (spill sizes) is not known here. Get it from `compiled.n_regs` / `n_spills` on Kaggle to apply the occupancy math.
- Final competition GPU unknown. If it is Ampere (A10/A100/L4) or Hopper, re-tune: tensor-core dots with bf16 native, num_stages pipelining, bigger shared memory, more SMs (e.g. 108 on A100 per FA1). The CTA-count targets above then scale with the SM count.
