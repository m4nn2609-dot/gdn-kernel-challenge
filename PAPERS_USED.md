# Papers and sources — GDN kernel challenge

Running list of every outside idea: what we **use in the code** (must be credited in the PDFs and the
presentation, rule 1), what we **tested and rejected** (with the measurement), and what we **looked at** for later.
Last updated: 31 Dec 2026.

## 1. Used in the submission (credit these)

| Source | What we took | Where in our code |
|---|---|---|
| Yang, Kautz, Hatamizadeh — *Gated Delta Networks: Improving Mamba2 with Delta Rule*, ICLR 2025 — [arXiv 2412.06464](https://arxiv.org/abs/2412.06464) | The model's recurrence and the chunkwise form of the gated delta rule | `solution.py` gdn_prefill (chunked), gdn_decode |
| Yang, Wang, Zhang, Shen, Kim — *Parallelizing Linear Transformers with the Delta Rule over Sequence Length*, NeurIPS 2024 — [arXiv 2406.06484](https://arxiv.org/abs/2406.06484) | The WY / UT form inside a chunk: Tinv = (I + A)^-1, w = Tinv(beta k), u = Tinv(beta v) | `solution.py` gdn_prefill_inv/prep/scan kernels |
| flash-linear-attention (FLA), Yang & Zhang, MIT licence — [github.com/fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | Ideas: blocked 16x16 triangular inverse; scan kernel that owns a slice of state columns (chunk_delta_h); 1-warp, BV=8 decode config (fused_recurrent); fused intra-chunk w/u | `solution.py` (each place says so in a comment) |
| Liou, Nover, Naik, Skliar, Shovkun, Shahaf, Dao — *ReplaySSM: Cache SSM Inputs, Not State*, 2026 — [arXiv 2610.13778](https://arxiv.org/abs/2610.13778), [blog](https://tridao.me/blog/2026/replayssm/) | Decode keeps a state checkpoint + buffer of (u, k, g); state rebuilt on-chip, written back every 16 tokens | `fast_backbone.py` gdn_replay_kernel (v9) — measured 8% faster decode at batch 64 |
| Dao et al. — *FlashAttention* [arXiv 2205.14135](https://arxiv.org/abs/2205.14135) / *FlashAttention-2* [arXiv 2307.08691](https://arxiv.org/abs/2307.08691) | Online softmax (running max / sum) | `fast_backbone.py` attn_decode_kernel; prefill uses PyTorch SDPA's flash backend |
| Dao, Haziza, Massa, Sizov — *Flash-Decoding for long-context inference*, 2023 — [blog](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) | Split the KV cache across programs, merge partial softmaxes | `fast_backbone.py` attn_decode / attn_merge |
| llama.cpp Q8_0 format — [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | 8-bit weights, one absmax scale per 32 weights | `fast_backbone.py` Linear, int8_matvec / int8_matmul |
| Split-K GEMM (classic; see e.g. Hoque et al., *Accelerating a Triton Fused Kernel for W4A16 Quantized Inference with SplitK*, [arXiv 2402.00025](https://arxiv.org/abs/2402.00025)) | Splitting the reduction dimension so skinny matrices fill all SMs | `fast_backbone.py` int8_matmul_kernel (KS), partial sums added in add_rmsnorm |
| NVIDIA CUDA Graphs (PyTorch `torch.cuda.CUDAGraph`) | Record one decode step, replay it | `fast_backbone.py` decode() |
| Liu et al. — *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, ICML 2024 — [arXiv 2402.02750](https://arxiv.org/abs/2402.02750) (also KVTuner, [arXiv 2502.04420](https://arxiv.org/abs/2502.04420)) | Quantise the KV cache per token; we use plain int8 with one absmax scale per (token, kv head), not KIVI's 2-bit scheme | `fast_backbone.py` attn_prep_kernel (`_store_int8_row`), attn_decode_kernel (v11) — decode b64 −12%, top-1 99.59–99.77% |

### 1b. Our own (no outside source found; search again before calling any of these new in a PDF)

| Idea | Where | Measured |
|---|---|---|
| L2 read-ahead: during batch-1 decode a small kernel on a second stream (SMS/4 programs) reads the next weights into L2 while the small kernels between matvecs run; both streams in one CUDA graph | `fast_backbone.py` l2_prefetch_kernel, `_pf_plan` (v12) | decode b1 −10% (1.548 → 1.397 ms); a 1-program-per-SM version only −1% (it slowed its neighbours) |
| Fusing q/k norm + RoPE + q write + int8 KV-cache write into one kernel | `fast_backbone.py` attn_prep_kernel | replaces ~20 small ops per attention layer |
| Folding the int8 KV scales into the attention math (k scale on the scores, v scale on the softmax weights) | attn_decode_kernel (v11) | no dequantised tile is ever built |
| Prefill in ~4096-token slices for L2 locality | `fast_backbone.py` prefill (PREFILL_TOKENS) | 8×4096 prefill 15% faster than 16384-token slices |
| Choosing the fused or split gdn_prefill path by timing both on the first call of each size bucket | `solution.py` `_pick_fused` (v10) | gdn_prefill 64×512 2.84 → 1.97 ms with the fused scan |
| Split-K partial sums added inside the next add_rmsnorm (no extra reduction kernel) | int8_matmul_kernel + add_rmsnorm_kernel | decode with few-row matrices fills all SMs |

## 2. Tested and rejected (our measurements, good for the presentation)

| Idea / source | Result we measured | Why rejected |
|---|---|---|
| FP8 matmuls for prefill (Micikevicius et al., *FP8 Formats for Deep Learning*, [arXiv 2209.05433](https://arxiv.org/abs/2209.05433)) | Dev-set top-1 98.2–98.5% in every variant (needs ≥ 98%) | Too close to the cliff |
| 4-bit weights for the MLP (group-wise int4, GPTQ/AWQ style) | Top-1 91–94%, KL 1.7e-2 to 4.1e-2 | Fails the accuracy check |
| Transposed weight layout for cuBLAS | 87.8 vs 87.4 ms per forward | No gain |
| gdn_decode variants (cache hints, persistent loop, 7 tilings) | All within 1% | Already at the memory limit |
| int8→fp16 bit-trick dequant in the 8-bit matmul | Identical results, no speedup | Conversion is not the bottleneck |
| silu fused into the batched 8-bit matmul | decode b64 4.76 → 4.98 ms | Every program redid the work (kept only for batch 1) |
| W8A8 prefill matmuls, int8 weights per row + inputs per token (SmoothQuant-style without smoothing) | Dev top-1 97.90%, long prompts 96.9–97.5% | Fails the accuracy check (activation outliers) |
| Same, MLP down projection kept fp16 | Dev 98.66%, 64×300 98.83%, prefill KL 1.06e-2 | Too close to the limits |
| W8A8 with one scale per 128 numbers (g128; similar in spirit to the fine-grained FP8 scaling of the DeepSeek-V3 report, arXiv 2412.19437 — check before citing) | Dev 99.36% (passes) | Not built: needs our own int8 GEMM, and costs accuracy margin |
| Trimming the batch-1 matvec tile configs | 1.540 vs 1.546 ms | No gain in the real decode |

## 3. Found by research, not used yet (candidates)

Links collected by research agents on 31 Dec 2026; open each one again before citing it in a PDF.

| Source | Idea | Status |
|---|---|---|
| FlashQLA (QwenLM) — [arXiv 2611.32039](https://arxiv.org/abs/2611.32039); FLA `fla/ops/cp` | Exact context parallelism for Gated DeltaNet ([S | M] trick) | Candidate for 1×16384 |
| TFLA, Beck et al. — [arXiv 2503.14376](https://arxiv.org/abs/2503.14376) | Bigger chunks (64+) | Candidate |
| FLA `solve_tril` recursive doubling | Tensor-core triangular inverse | Candidate |
| MARLIN, Frantar et al. — [arXiv 2408.11743](https://arxiv.org/abs/2408.11743) | Better int8/int4 GEMM layout and pipelining | Candidate for decode b64 |
| FlashFormer — [arXiv 2505.22758](https://arxiv.org/html/2505.22758v2); MPK — [arXiv 2512.22219](https://arxiv.org/abs/2512.22219); Hazy Research *No Bubbles* — [blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) | Fewer kernels / megakernel decode | Candidate for decode b1 |
| LeapQuant — [arXiv 2609.38166](https://arxiv.org/abs/2609.38166) | int8 state checkpoint for ReplaySSM | Maybe later |
| FP6-LLM — [arXiv 2401.14112](https://arxiv.org/abs/2401.14112) | 6-bit weights | Skipped (4-bit already failed; high effort) |
| Nemotron 3 Super, §4.3 — [arXiv 2604.12374](https://arxiv.org/html/2604.12374) | fp16 SSM state needs care (stochastic rounding) or drifts | We already keep the decode state in fp16; measured 99.65% top-1, and ReplaySSM rounds it only every 16 steps |
| Dual (gate+up) GEMM with fused SiLU epilogue — [arXiv 2607.02521](https://arxiv.org/abs/2607.02521) | Skip writing the MLP intermediate in prefill | Candidate (needs a Triton GEMM as fast as cuBLAS) |
| FlashNorm — [arXiv 2407.09577](https://arxiv.org/html/2407.09577v3) | Fold RMSNorm into the next matmul | Candidate for batch-1 decode fusion |
| Power capping and memory power — [arXiv 2604.11391](https://arxiv.org/html/2604.11391); CUTLASS measurement guidelines — [docs](https://docs.nvidia.com/cutlass/4.6.0/media/docs/cpp/gemm_performance_measurement_methodology_guidelines.html) | Under a power cap, fewer DRAM bytes leave more power for the SMs; tune in steady state | Background for L4 (72 W) choices |
| LASP-2 — [arXiv 2502.07563](https://arxiv.org/abs/2502.07563); Comba — [arXiv 2506.02475](https://arxiv.org/abs/2506.02475); FlashHead — [arXiv 2603.14591](https://arxiv.org/abs/2603.14591); QServe — [arXiv 2405.04532](https://arxiv.org/abs/2405.04532) | — | Skipped: no delta rule / changes the model / no full logits / too lossy |
