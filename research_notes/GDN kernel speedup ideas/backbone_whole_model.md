# Whole-model inference speed techniques for the Part 2 Backbone (Qwen3.5-0.8B on T4)

Context used throughout (from the local challenge files, cited as local paths):
- Backbone contract: `prefill(input_ids [B,T], max_len)` returns last-position logits `[B, vocab]` "in any float dtype"; `decode(input_ids [B])` returns `[B, vocab]`. `max_len = T + decode steps`, "so caches can be preallocated". `__init__` is not timed. — [GDN_Kernel_Challenge.pdf §4.1](../../GDN_Kernel_Challenge.pdf)
- Allowed: "change the code, fuse operations, re-layout weights (e.g. concatenate projections), and use CUDA graphs, persistent kernels or a megakernel; quantize, prune or otherwise approximate the weights, and compute in lower precision; ... manage caches however you like." Not allowed: "skip layers or tokens; return anything but the model's real logits for every vocabulary entry." — [GDN_Kernel_Challenge.pdf §4.2](../../GDN_Kernel_Challenge.pdf)
- Accuracy calibration: "exact implementations agree on 99.1–100% of positions: two optimized bf16 kernel sets score 99.1–99.2% (also 99.2% on a 43,000-position test set), and the base model with fp32 logits scores 100%". Pass gate is 98% tie-aware top-1 and mean KL < 1e-2. — [GDN_Kernel_Challenge.pdf §4.3](../../GDN_Kernel_Challenge.pdf); [gdnbench/settings.py](../../gdnbench/settings.py) (`E2E_TOP1_MIN = 0.98`, `E2E_KL_MAX = 1e-2`)
- Scored scenarios: `prefill_b1_t4096`, `prefill_b8_t512`, `decode_b1_ctx512` (32 steps), `decode_b32_ctx256` (32 steps); limits `max_batch=64, max_prompt=4096, max_decode_steps=256`. — [gdnbench/settings.py](../../gdnbench/settings.py)
- Rules: disqualifying to cache "results between calls"; must not change "TF32 and matmul-precision flags, cuDNN settings, the default dtype or device, allocator settings and environment variables"; GPU memory held between calls is allowed for "your backbone's weights, caches and CUDA-graph pools"; all work "finished, or ordered on the current stream" on return; no monkey-patching. — [GDN_Kernel_Challenge.pdf, Rules 3–4](../../GDN_Kernel_Challenge.pdf)
- Baseline pipeline: eager PyTorch, one call at a time, "without CUDA graphs"; the organizers' own guide suggests "Capture decode steps in CUDA graphs (torch.cuda.CUDAGraph) ... use preallocated caches (you know max_len at prefill) and capture once per batch size. The evaluation's warm-up runs before every timed scenario." — [CODEBASE.md §4b](../../CODEBASE.md)
- Baseline model code facts: LM head is tied to `embed_tokens` (`F.linear(h, self.embed)`); prefill already slices `h[:, -1:]` before the LM head; GDN layer issues 4 separate in-projections (qkv, z, b, a); MLP is `down(silu(gate(x)) * up(x))` with three separate GEMMs; attention decode uses SDPA on `cache.k[i][:, :, :pos0+T]` (a growing slice), RoPE cos/sin computed from a host-side `pos0`; attention has q_norm/k_norm, partial rotary, and a sigmoid output gate. — [gdnbench/model.py](../../gdnbench/model.py), [gdnbench/weights.py](../../gdnbench/weights.py) ("The LM head is tied to embed_tokens")

---

## Q1. Hazy Research "No Bubbles" megakernel: what it eliminates, speedups, and what is practical for us

### Takeaway
The megakernel removes kernel-boundary costs (launch, setup/teardown, straggler tails, memory-pipeline bubbles) and reached ~78% of H100 bandwidth vs ≤50% for vLLM/SGLang on Llama-1B batch-1 decode (≈2.5x vs vLLM, >1.5x vs SGLang on H100). A full interpreter-style megakernel is a research-team-scale effort; the practical takeaways for us are CUDA graphs first, then aggressive per-layer fusion of exactly the ops they fused, and only then (maybe) persistent kernels.

### Cited Findings
- Overheads named: each of the "hundred separate kernels" in a forward pass needs setup/teardown with no useful work; a kernel cannot start until all thread blocks of the previous kernel finish (straggler tails — e.g. a 512-block down projection on 148 SMs leaves 80 SMs idle at the end on B200); after a kernel starts the GPU waits "thousands of cycles" to load weights/activations (memory pipeline bubbles). — [Hazy Research, No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Launch cost measured on H100: ~2.1 µs per dummy kernel on a stream, ~1.3 µs with CUDA graphs. — [Hazy Research](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Programmatic Dependent Launch (PDL) was judged too coarse (`cudaGridDependencySynchronize` makes attention wait for all of Q/K/V instead of starting heads as they become ready); CUDA graphs/streams/PDL "still leave a lot on the table." — [Hazy Research](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Bandwidth utilization at batch 1: vLLM/SGLang ≤50% of H100 bandwidth; megakernel 78%. Back-of-envelope: H100 limit ≈1,350 forward passes/s (3.35 TB/s ÷ 2.48 GB); with 7 kernels/layer × 16 layers × ~5 µs stall ≈ 770 passes/s for a kernel-based design. — [Hazy Research](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Speedups (batch 1, 32-token prompt, 128 generated tokens, no speculation): H100 "almost 2.5x faster than vLLM", "over 1.5x faster than SGLang"; B200 "over 3.5x" vs vLLM and >1.5x vs SGLang. H100 forward pass "under one millisecond", B200 "under 680 microseconds" (their B200 breakdown sums to ~600 µs — minor internal inconsistency). — [Hazy Research](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Fused "instructions": RMSNorm+QKV+RoPE; attention; attention reduction; O-projection+residual; RMSNorm+up-gate+SiLU; down-projection+residual; RMSNorm+LM head. — [Hazy Research](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Design: per-SM instruction interpreter built from one CUDA template; schedules built in Python ahead of time and reused; 213 kB shared memory split into 13×16 KiB pages that instructions request/release so the next instruction's weight loads start early; synchronization by global-memory counters (down-projection waits on 4 chunk counters, not the whole intermediate). — [Hazy Research](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- B200 time breakdown (~600 µs): 250 µs activation store/consistency/load; 200 µs RMSNorm + matrix-vector (~95% matvec; CUDA cores better than tensor cores on Hopper); 30 µs waiting on weights (~40% of it the LM head); 40 µs warp sync (~60 ns per async barrier); 80 µs setup/other. — [Hazy Research](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Code is open-source (github.com/HazyResearch/Megakernels); no engineering-effort estimate given. — [Hazy Research](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)

### Inferences
- Our situation is much more launch-bound than theirs: baseline decode b1 ctx512 is ~39 ms/step on T4 while the pure weight-read floor is ~1.5 GB / 320 GB/s ≈ 4.7 ms (≈6–7 ms at a realistic ~70% of peak). So >80% of baseline decode time is host/launch overhead, and CUDA graphs alone capture most of the megakernel's gains for us. The remaining "bubble" gap (straggler tails + per-kernel ramp-up), which the megakernel targets, is a second-order 10–30% effect once graphs + fusion are in.
- Rough count: ~15–25 kernels per layer × 24 layers ≈ 400–600 launches per decode step in the baseline. With graphs at ~1–2 µs/launch (H100 number; T4 likely similar or worse), that is ~0.5–1 ms residual — meaningful vs a ~5–7 ms target, so cutting the kernel count by fusion still matters after graphs.
- The megakernel needs hand-written CUDA (ThunderKittens-style), a custom scheduler and counter-based sync — weeks of expert work, and it is tuned per GPU (SM count, smem size). With the final GPU unknown and a beginner author, a full megakernel is not practical. A "light" version is: (a) one CUDA graph per decode step, (b) fused per-layer Triton kernels following their instruction list, (c) optionally a persistent fused GDN-decode kernel per layer.
- Their finding that the LM head is ~40% of weight-wait time is consistent with our model: the tied 248,320×1024 head is ~508 MB bf16, ~1/3 of all decode weight bytes.

### Gaps
- No absolute vLLM/SGLang per-step latencies in the post, and no measurements on older GPUs (T4/Turing) — launch costs on T4 were not found.
- Engineering effort (person-weeks) is not stated.

---

## Q2. CUDA graphs in PyTorch for the decode step (and does capture count as "caching results"?)

### Takeaway
Capturing the whole decode step as one `torch.cuda.CUDAGraph` per batch size is the single largest, zero-accuracy-risk win for decode b1 (launch-bound). It requires static shapes and addresses: static input/output buffers, preallocated KV/conv/SSM state buffers, a device-side position counter, and a graph-safe attention-decode kernel (the baseline's growing `[:pos0+T]` SDPA slice is not capturable as-is). Capturing caches the work schedule, not results; the organizers explicitly recommend it and list CUDA-graph pools as allowed memory.

### Cited Findings
- Why: "a graph replay skips all layers of argument setup and kernel dispatch"; the whole graph is submitted with one launch call; most useful when the network is graph-safe and CPU-bound. — [PyTorch CUDA semantics: CUDA Graphs](https://docs.pytorch.org/docs/2.15/notes/cuda.html)
- Constraints: capture must be on a non-default stream (`torch.cuda.graph` provides one); CPU–GPU syncs such as `.item()` are prohibited; dynamic control flow prohibited (except `torch.cond()`); "Dynamic shapes are prohibited"; every replay reads/writes the same virtual addresses; you must keep references to static input/output tensors, copy new data into static inputs before replay and read results from static outputs; CPU work is not captured and is elided on replay; warm up with a few eager iterations on a side stream before capture; only one capture per process at a time and no non-captured CUDA work during capture. — [PyTorch CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html)
- Partial capture: `torch.cuda.make_graphed_callables()` graphs the safe sections and leaves unsafe parts eager. — [PyTorch CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html)
- Memory pools: each capture gets a private pool by default; pools can be shared via the `pool=` argument (`g.pool()`), safe only if graphs replay in capture order and never concurrently; replaying one graph sharing a pool can overwrite another's outputs unless you `clone()` them. — [PyTorch CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html)
- Graph memory overhead: NVIDIA used 64 KB of device memory per kernel launch in a CUDA graph up to CUDA 12.4 / driver 550+, "significant with many CUDAGraph re-recordings." — [PyTorch docs: CUDAGraph Trees](https://pytorch.org/docs/main/torch.compiler_cudagraph_trees) (via search snippet)
- vLLM: graphs are keyed by shape; uniform decode batches keyed by request count; the dispatcher "picks the smallest graph that fits the batch" (i.e., pads up to a captured size) and falls back to eager if none fits. Modes: PIECEWISE (attention and other unsupported ops stay eager, rest in graphs), FULL, FULL_DECODE_ONLY ("full CUDA Graph for uniform decode, no cudagraph for prefill/mixed"), FULL_AND_PIECEWISE (default; "requires the most memory and takes the longest to capture"). Warmup is an eager dummy run, and for full graphs attention must be run explicitly during warmup. — [vLLM docs: CUDA Graphs design](https://docs.vllm.ai/en/latest/design/cuda_graphs.html)
- gpt-fast: `decode_one_token = torch.compile(decode_one_token, mode="reduce-overhead", fullgraph=True)` (reduce-overhead = CUDA graphs); prefill compiled separately (`fullgraph=True, dynamic=True`) only when `--compile_prefill`; static KV cache via `model.setup_caches(max_batch_size, max_seq_length)`; position passed as a device tensor `input_pos = torch.tensor([T], device=device)` incremented each step. — [gpt-fast generate.py](https://raw.githubusercontent.com/pytorch-labs/gpt-fast/main/generate.py)
- The challenge's own guide: "Capture decode steps in CUDA graphs ... use preallocated caches (you know max_len at prefill) and capture once per batch size. The evaluation's warm-up runs before every timed scenario." — [CODEBASE.md §4b](../../CODEBASE.md)
- Rules explicitly permit holding "CUDA-graph pools" between calls, and only disqualify "caching results between calls". — [GDN_Kernel_Challenge.pdf Rules 3–4](../../GDN_Kernel_Challenge.pdf)
- The kernel benchmark checks that "new data written into the same buffers must give the new answer (rules out caching results by pointer)". — [gdnbench/kernel_bench.py line 186](../../gdnbench/kernel_bench.py)

### Inferences
- "Caching results" vs graphs: a CUDA graph stores the *sequence of kernels and their pointer arguments* (a schedule); every replay re-executes all math on whatever is in the static input buffer, so outputs change with inputs — exactly the property the evaluator tests for. Organizers name graph pools as allowed memory and suggest graphs in CODEBASE.md, so this is clearly legitimate. The Methodology PDF should state this explicitly (interview question).
- What must change in the model for capture:
  1. Static buffers per batch size B: `ids_buf [B]`, `logits_buf [B, vocab]`, a device `pos` tensor, conv states, fp32 SSM states, KV caches. Prefill writes into these same buffers (so decode graph addresses stay valid).
  2. RoPE: compute cos/sin from the device `pos` (or index a precomputed cos/sin table with `pos`), not from Python `pos0`.
  3. KV write at a device index (`index_copy_`/custom kernel) instead of Python slicing.
  4. Attention decode: replace `SDPA(q, K[:, :, :pos0+1], ...)` (shape grows every step → not capturable) with a Triton decode-attention kernel that reads `seq_len` from a device tensor and loops over KV blocks (flash-decoding style), or run SDPA over the full `max_len` buffer with a mask (simpler, wasteful at long max_len).
  5. Increment `pos` inside the graph (or via a tiny copy before replay).
- KV-buffer sizing vs graph keys: graph addresses depend on the KV buffer, whose size depends on `max_len`. Options: (a) key graphs by (B, capacity bucket) with capacity = max_len rounded up (e.g. 512/1024/2048/4352); (b) allocate a single max-capacity KV per B if memory allows (check: 6 layers × 2 × B × n_kv_heads × 4352 × head_dim × 2 bytes — at B=64 this can be multiple GB, so bucket it). GDN conv/SSM states are length-independent (fixed size per B), which makes this hybrid model unusually graph-friendly: only 6 of 24 layers have a growing cache.
- Capture lazily on the first `decode()` for a new key (the timed decode scenarios have an untimed warm-up, so capture lands outside timing; doing capture inside `prefill()` would add it to the timed prefill scenarios). Keep a small dict of graphs; consider padding B up to buckets (1,2,4,8,16,32,48,64 like vLLM) to bound graph count/memory (~400–600 kernels × 64 KB ≈ 25–40 MB per graph on older CUDA).
- Return `logits_buf.clone()` (or a fresh tensor) from `decode()`: the next replay overwrites the static output, and the evaluator may hold references across steps. Cost is small (b32: 32×248,320×4 B ≈ 32 MB copy, ~0.2 ms on T4; b1 negligible) — or have the graph's last kernel write into a fresh tensor allocated per call outside the graph (copy is simpler).
- Stream rule: `replay()` launches on the current stream, which satisfies "ordered on the current stream". `torch.cuda.graph` captures on a side stream; after capture, make the current stream wait on it (or synchronize — capture is rare and untimed).
- Triton autotune: autotuning benchmarks configs with syncs and cannot run during capture; the eager warm-up run before capture triggers autotune for that shape. Prefer fixed configs (or `key=` that does not include B) so new B values don't re-autotune.
- Prefill graphs: much less valuable (T=4096 is GPU-bound), and T varies 1–4096, so graphing prefill would need per-(B,T) graphs — not worth it except perhaps tiny prompts.

### Gaps
- The default vLLM capture-size list and exact padding rule were not on the fetched page.
- No measured T4 launch overhead or graph-replay overhead numbers found.

---

## Q3. torch.compile ("reduce-overhead" / "max-autotune") as a backbone speedup; global-state concerns

### Takeaway
torch.compile can deliver graphs + fusion with little code (gpt-fast's approach), but for this challenge it is fragile: bf16 is not natively supported by Inductor on T4, shapes vary widely (B 1–64, T 1–4096) causing recompiles/re-recordings, compilation happens lazily inside timed calls unless warmed, and the common tuning knobs (`torch._inductor.config.*`) are process-global module state, which the rules forbid changing. Recommendation: hand-written CUDA-graph capture + Triton kernels instead; torch.compile at most as a local experiment, using only per-call arguments.

### Cited Findings
- gpt-fast uses `mode="reduce-overhead", fullgraph=True` on the decode function and also sets global Inductor flags: `torch._inductor.config.coordinate_descent_tuning = True`, `torch._inductor.config.triton.unique_kernel_names = True`, `torch._inductor.config.fx_graph_cache = True`, `torch._functorch.config.enable_autograd_cache = True`. — [gpt-fast generate.py](https://raw.githubusercontent.com/pytorch-labs/gpt-fast/main/generate.py)
- gpt-fast results (Llama-2-7B, batch 1, A100): base 104.9 tok/s; int8 weight-only 155.58 tok/s; int4 (G=32) 196.80 tok/s. — [gpt-fast README](https://github.com/pytorch-labs/gpt-fast)
- CUDAGraph Trees (reduce-overhead) "re-record CUDAGraph for every unique shape of an input tensor"; profitable "when there are limited shapes (e.g., batch sizes in inference)", not when shapes change frequently; a config `triton.cudagraph_skip_dynamic_graphs` skips graphs for symbolic-shape inputs. — [PyTorch CUDAGraph Trees docs](https://pytorch.org/docs/main/torch.compiler_cudagraph_trees) (search snippets); [dev-discuss: CUDAGraphs in PyTorch 2.0](https://dev-discuss.pytorch.org/t/cudagraphs-in-pytorch-2-0/1428)
- Inductor on T4 emits "Tesla T4 does not support bfloat16 compilation natively, skipping". — [earino blog: bf16 on T4](https://earino.github.io/applied-deep-learning/site/blog/05_bf16_on_t4.html)
- Rules forbid changing PyTorch/CUDA settings and monkey-patching any module. — [GDN_Kernel_Challenge.pdf Rule 4](../../GDN_Kernel_Challenge.pdf)

### Inferences
- `torch.compile(fn, mode=..., fullgraph=..., dynamic=...)` arguments are per-function and do not by themselves flip TF32/matmul flags, but anything like `torch._inductor.config.X = ...` or `torch._dynamo.config.X = ...` mutates module-global state shared with the evaluator and base model — treat as forbidden (or at minimum restore it, which reviewers may still flag). Note also that `max-autotune` benchmarks many GEMM configs at first call (slow, and inside the evaluator's process).
- Lazy compilation: compile happens on the first call with a new shape, not in `__init__`. The correctness pass (many B/T combos) and the per-scenario warm-up would absorb most of it, but Dynamo's recompile limit can make the function fall back to eager for unseen shapes, silently losing the speedup.
- reduce-overhead's outputs are overwritten on the next replay (same clone requirement as manual graphs).
- Given the bf16 limitation on T4 and our own Triton kernels (which Dynamo must trace around or treat as opaque), manual `torch.cuda.CUDAGraph` gives the same launch-overhead win with full control and explainability for interviews.

### Gaps
- Could not fetch the current CUDAGraph Trees page text directly (redirect); limitations quoted from search snippets.
- Did not verify whether `torch.compile` with `mode="max-autotune"` internally toggles any global flags at runtime.

---

## Q4. Quantization: weight-only INT8, LM head, SmoothQuant (W8A8), LLM.int8() — bandwidth vs the 98% gate

### Takeaway
Decode is weight-bandwidth-bound once launch overhead is gone, so weight-only INT8 (per-output-channel scales, dequant in a Triton GEMV, fp32 accumulate) can roughly halve weight bytes (~1.5 GB → ~0.75 GB) with low–medium accuracy risk — but our accuracy margin is thin (~1 percentage point: exact bf16 reimplementations already score 99.1–99.2% vs the 98% gate). LLM.int8() is a clear no (it slows down d=1024 matmuls ~5x). SmoothQuant W8A8 is theoretically useful for compute-bound prefill on T4's INT8 tensor cores but carries high accuracy risk with our margin, needs calibration data, and needs custom INT8 GEMM kernels — low priority.

### Cited Findings
- LLM.int8() speed (Table 5, first FFN layer of GPT-3-sized models, speedup vs 16-bit): at model dimension 1024 — Int8 without overhead 1.08x; vector-wise (custom kernels) 0.49x; LLM.int8() (vector-wise + decomposition) 0.20x; absmax PyTorch+NVIDIA 0.24x. At 768: LLM.int8() 0.14x. Only at 5140+ (13B) does LLM.int8() exceed 1x (1.22x), 1.81x at 12288. — [Dettmers et al., LLM.int8(), arXiv 2208.07339, App. D Table 5](https://arxiv.org/abs/2208.07339)
- "The quantization overhead can slow inference for models with less than 6.7B parameters, as compared to a FP16 baseline"; "Int8 matrix multiplication itself only yields an advantage if the entire GPU is well saturated, which is only true for large matrix multiplication. This occurs only in LLMs with a model dimension of 4096 or larger"; "Models with model size 2560 or smaller are slowed down." — [LLM.int8() §3.4 & App. D](https://arxiv.org/abs/2208.07339)
- LLM.int8() mixed-precision decomposition: outlier threshold α = 6.0; outlier features are ~0.1% of feature dimensions; systematic outliers in all layers emerge at ~6.7B parameters. — [LLM.int8()](https://arxiv.org/abs/2208.07339)
- Small models are not automatically easy to quantize with W8A8: C4 perplexity at 125M — FP32 25.65 vs Int8 absmax 87.76, absmax row-wise 30.93, zeropoint vector-wise 25.72, LLM.int8() 25.83; at 1.3B — FP32 15.91 vs absmax 16.55, absmax vector-wise 16.82, LLM.int8() 15.93. — [LLM.int8() Table 1](https://arxiv.org/abs/2208.07339)
- End-to-end LLM.int8() BLOOM-176B per-token latency (ms) batch 1/8/32: bf16 8×A100 239/32/9.94 vs LLM.int8() 8×A100 253/34/10.44 ("slightly slower"). — [LLM.int8() Table 6](https://arxiv.org/abs/2208.07339)
- SmoothQuant method: per-input-channel smoothing `Y = (X diag(s)^-1)(diag(s) W)`, `s_j = max|X_j|^α / max|W_j|^(1-α)`; α = 0.5 "a general sweet spot for all the OPT and BLOOM models"; larger α (e.g. 0.75) when activation outliers are more significant (GLM-130B); α=0.85 appears for Llama-2-13B; smoothing factors folded offline into the preceding layer's parameters (e.g. LayerNorm weights), extra scaling needed when input comes from a residual add. — [Xiao et al., SmoothQuant, arXiv 2211.10438 §4](https://arxiv.org/abs/2211.10438)
- SmoothQuant quantizes linear layers and attention BMMs to INT8 while keeping Softmax, LayerNorm, ReLU etc. in FP16; schemes: O1 = per-tensor weight + per-token dynamic activation; O2 = per-tensor dynamic; O3 = per-tensor static. — [SmoothQuant Table 2 / §5](https://arxiv.org/abs/2211.10438)
- Accuracy: naive W8A8 on OPT-175B "produce[s] nearly random results"; SmoothQuant O1/O2 match FP16, O3 degrades ~0.8–1% on some models (attributed to static statistics mismatching real samples); "works consistently for smaller LLMs" across OPT scales. — [SmoothQuant §5.2](https://arxiv.org/abs/2211.10438)
- Speed: PyTorch W8A8 (CUTLASS INT8 GEMM) up to 1.51x on OPT-30B (A100); FasterTransformer up to 1.56x; ~2x memory reduction; "the larger the model, the more significant the acceleration"; LLM.int8() "is almost always slower than the FP16 baseline". Table 11 (batch 4, ms, OPT-13B seq 256/512): FP16 152.6/296.3; LLM.int8() 237.1/371.5; SQ-O1 124.5/243.3; SQ-O3 112.1/223.1. Decode-stage OPT-30B 1 GPU, BS1 seq512: 422 → 314 ms (1.35x). — [SmoothQuant Fig. 8, Tables 8 & 11](https://arxiv.org/abs/2211.10438)
- Weight-only quantization bandwidth precedent: gpt-fast int8 weight-only raised Llama-2-7B batch-1 decode from 104.9 to 155.58 tok/s (1.48x) on A100. — [gpt-fast](https://github.com/pytorch-labs/gpt-fast)
- W8A16 (weight-only) "still performs computation in BF16, leading to a smaller model, but providing no compute speedup" (it helps bandwidth-bound decode, not compute-bound prefill). — [Red Hat Developer: W8A8 INT8 results](https://developers.redhat.com/articles/2026/09/14/understanding-w8a8-int8-llm-quantization-accuracy-and-performance-results)
- Per-channel W8A8 is safe with negligible loss for most open models tested (LLaMA3-70B the exception, degradation mostly from weights). — [Qin, arXiv 2408.15301](https://arxiv.org/html/2408.15301v1)
- T4: INT8 130 TOPS, INT4 260 TOPS, FP16 mixed precision 65 TFLOPS; memory bandwidth 320 GB/s (later NVIDIA materials) vs 300 GB/s in the original 2018 datasheet. — [NVIDIA T4 datasheet](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf); [NVIDIA T4 product brief](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-product-brief.pdf)
- Accuracy margin: exact implementations 99.1–99.2%; base with fp32 logits 100%; gate 98%. — [GDN_Kernel_Challenge.pdf §4.3](../../GDN_Kernel_Challenge.pdf); [gdnbench/settings.py](../../gdnbench/settings.py)

### Inferences
- Byte budget per decode step (bf16): LM head/embedding 248,320 × 1024 × 2 B ≈ 508 MB; the whole weight set ≈ 1.5 GB (spec: "private copy of the weights (1.5 GB)"). Floor at 320 GB/s ≈ 4.7 ms; with INT8 weights ≈ 2.4 ms. For decode b32 ctx256 the fp32 GDN state also streams every step: 18 layers × 32 × 16 heads × 128×128 × 4 B ≈ 604 MB read + 604 MB written ≈ 1.2 GB → floor ≈ (1.5 + 1.2)/320 ≈ 8.5 ms bf16, ≈ 6.1 ms with INT8 weights. So INT8 weights give up to ~1.9x on the weight part at b1 but only ~1.4x at b32 (state traffic dominates); don't quantize the state (base model keeps it fp32; errors accumulate over up to 4352 recurrent steps — high risk).
- Risk ranking (with ~1.1 pp margin, all must be validated on `data/dev_test_set.json` and ideally a larger self-made set):
  - Weight-only INT8, per-output-channel symmetric, MLP + GDN projections + attention projections, fp32 accumulation: **low–medium** risk. Group-wise scales (e.g. 128) reduce risk further for little bandwidth cost.
  - Weight-only INT8 on the LM head: **medium–high** risk — it directly perturbs the final logits where near-ties decide top-1; ~1/3 of bytes, so tempting. Try per-row (per-vocab-token) scales and measure; fall back to fp16 LM head.
  - INT4 weight-only: **high** risk for a 0.8B model with this margin; skip unless INT8 has a big surplus.
  - SmoothQuant W8A8 (activations INT8): **high** risk; requires calibration (must use generic text, not the test set — calibrating on eval data could be read as "only works for the evaluation data"); dynamic per-token (O1) is the safest variant. Benefit only on compute-bound prefill via INT8 tensor cores (2x peak over FP16 on T4), and needs a working INT8 MMA path in Triton/`torch._int_mm` on sm_75 — unverified. GDN layers have no LayerNorm-before-linear structure everywhere (the gated norm before out_proj, conv before nothing) so smoothing-factor folding is not uniform.
  - LLM.int8(): **does not fit** — 0.20x speed at d=1024 per the paper's own table; its purpose is memory, not speed.
  - FP8: **does not fit on T4** — datasheet lists only FP32/FP16/INT8/INT4 tensor-core precisions.
- Weight-only INT8 at decode does not need INT8 tensor cores: it is a dequant-in-register GEMV (load int8 + scale, convert to fp16/fp32, FMA). At b32 it becomes a small GEMM (M=32) where dequant-then-fp16-MMA in Triton works.
- Bonus accuracy lever: the spec says fp32 logits score 100% (tie-aware). Returning fp32 logits (fp32-accumulated LM head, no bf16 rounding of logits) costs nothing in bandwidth and gives back margin to spend on quantization.

### Gaps
- No published W8A16 accuracy numbers for 0.5–1B models (or for Qwen3.5 / Gated DeltaNet hybrids specifically) were found; must measure.
- Did not verify whether `torch._int_mm` or Triton `tl.dot` on int8 runs on INT8 tensor cores on sm_75.
- SmoothQuant speed tables are all on A100 with OPT 6.7B+; no data on T4 or sub-1B models.

---

## Q5. fp16 vs bf16 compute on T4 (sm_75)

### Takeaway
T4 tensor cores support FP16 (65 TFLOPS) but not BF16, so the baseline's bf16 GEMMs likely run on a slow non-tensor-core path; reported slowdowns are ~4x for bf16 vs fp16 on T4. Converting weights to fp16 once in `__init__` and running GEMMs in fp16 with fp32 accumulation is probably the biggest prefill win on T4, with low accuracy risk if the residual stream and reductions stay in fp32/bf16 and only normalized activations are cast to fp16. Must be made GPU-conditional because the final GPU is unknown (on sm_80+ bf16 is native and fp16 brings no speed).

### Cited Findings
- T4 tensor cores support fp16 but not bf16; `torch.cuda.is_bf16_supported()` returns True on T4 anyway; measured ModernBERT-base fine-tuning on Kaggle T4: bf16 1.29 s/batch vs fp16 0.30 s/batch (4.3x); suggested fix is to choose bf16 only when compute capability major ≥ 8. — [earino blog](https://earino.github.io/applied-deep-learning/site/blog/05_bf16_on_t4.html) (single blog, training workload, no variance reported)
- A commenter reports the T4 has neither vector nor tensor-core BF16 support so it must be emulated; XLA upcasts bf16 matmul to f32 on T4, and bf16 was still slower than f32 due to cast kernels. — [openxla/xla issue 12429](https://www.github.com/openxla/xla/issues/12429) (forum-grade evidence)
- T4 FP16/FP32 mixed precision: 65 TFLOPS; INT8 130 TOPS. — [NVIDIA T4 datasheet](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf)
- FP16 has more mantissa but a much smaller range than BF16; activations after SwiGLU in a 2B model trained in FP16 grew past 10,000, close to the FP16 limit (65504); common mitigations are keeping norm/softmax in fp32 or clamping. — [Defeating the Training-Inference Mismatch via FP16, arXiv 2510.26788](https://arxiv.org/pdf/2510.26788); [PCMind-2.1-Kaiyuan-2B report, arXiv 2512.07612](https://arxiv.org/pdf/2512.07612)
- Logits may be returned "in any float dtype"; lower-precision compute is explicitly allowed. — [GDN_Kernel_Challenge.pdf §4.1–4.2](../../GDN_Kernel_Challenge.pdf)

### Inferences
- Prefill compute estimate: ~0.5B non-embedding params × 2 FLOP × 4096 tokens ≈ 4 TFLOP per prefill scenario (both scored prefill scenarios are 4096 tokens). On FP16 tensor cores at a realistic 25–40 TFLOPS that is ~0.1–0.16 s; on a non-tensor-core bf16 path it would be several times slower. So fp16 GEMMs could be a multi-x win on both prefill scenarios and on the b32 LM head (2 × 32 × 1024 × 248,320 ≈ 16 GFLOP/step).
- Conversion bf16 → fp16 of weights is exact for normal-range values (bf16 has 8 significant bits, fp16 has 11), except magnitudes below ~6e-5 (fp16 subnormal range loses bits) or above 65504 — check `w.abs().max()` and the fraction of tiny weights per tensor in `__init__`; keep any problematic tensor (e.g. norm weights, A_log, dt_bias — already fp32 in the baseline) in fp32.
- Safe recipe: residual stream `h` in fp32 (or bf16), RMSNorm in fp32, cast the normalized output to fp16 for the GEMM, accumulate fp32, write the GEMM output in fp32/bf16 before adding to the residual. The SwiGLU product `silu(gate)*up` is the main overflow hotspot — compute in fp32 inside the fused kernel and check its max on real text before feeding fp16 to down_proj (or scale down_proj input/weights by a power of 2).
- This is a numerical difference comparable to "two optimized bf16 kernel sets" (99.1–99.2%) — likely low risk, but must be measured.
- Being GPU-conditional (`torch.cuda.get_device_capability()` checked in `__init__`) is a local decision, not a global flag change, so it respects Rule 4.

### Gaps
- No authoritative NVIDIA/PyTorch statement found on exactly which kernel cuBLAS uses for bf16 GEMM on sm_75, nor a direct GEMM microbenchmark — first experiment should be timing `[4096,1024]×[1024,3584]` and `[32,1024]×[1024,248320]` in bf16 vs fp16 on the Kaggle T4.
- No Qwen3.5-specific data on activation magnitudes / fp16 overflow.

---

## Q6. Fusion opportunities for the hybrid GDN/attention model (incl. attention on T4)

### Takeaway
After graphs, the next wins come from cutting memory passes and kernel count: concatenate projections that share an input (re-layout in untimed `__init__`), fuse residual-add+RMSNorm, fuse SiLU·mul into the gate/up GEMM output, fuse conv1d_decode + gates + gdn_decode (+ gated RMSNorm) into one decode kernel, and use a graph-safe Triton decode-attention kernel. These mirror the megakernel's instruction list and have zero accuracy risk when done in the same precision.

### Cited Findings
- Megakernel instruction fusions: RMSNorm+QKV+RoPE; O-proj+residual; RMSNorm+up-gate+SiLU; down-proj+residual; RMSNorm+LM head. — [Hazy Research](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Spec explicitly allows "re-layout weights (e.g. concatenate projections)" and "Re-layout weights in __init__, which isn't timed". — [GDN_Kernel_Challenge.pdf §4.2](../../GDN_Kernel_Challenge.pdf); [CODEBASE.md §4b](../../CODEBASE.md)
- Baseline per GDN layer: separate `F.linear` for qkv, z, b, a; conv slot; gdn slot; gated_rmsnorm slot; out-proj; plus `.contiguous()` copies on every slot input; per layer also 2 RMSNorms, 2 residual adds, 3 MLP GEMMs + silu + mul. Attention layer: separate q(+gate), k, v projections, q_norm/k_norm, partial RoPE via `torch.cat`, KV-cache slice writes, SDPA with `enable_gqa=True`, sigmoid gate, o-proj. — [gdnbench/model.py](../../gdnbench/model.py); [CODEBASE.md](../../CODEBASE.md) ("The real code also calls .contiguous() on every slot input")
- PyTorch SDPA has three backends (flash, memory-efficient, math); availability depends on GPU compute capability; the math backend is the hardware-neutral fallback. — [PyTorch SDPA tutorial](https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html)

### Inferences
- Concrete fusion list (ordered by expected value):
  1. **GDN in-projection concat**: qkv (6144) + z (2048) + b (16) + a (16) = 8224 output rows → one GEMM/GEMV per GDN layer (4 launches → 1; input read once). Same for attention q(+gate)/k/v → one GEMM.
  2. **MLP gate+up concat** ([7168, 1024]) → one GEMM, with SiLU(gate)·up fused into the GEMM epilogue (Triton) or a single elementwise kernel; avoids writing/reading two [tokens, 3584] tensors.
  3. **Residual add + RMSNorm** in one kernel (writes updated residual and normed fp16/bf16 output); 2 per layer → saves ~48 kernels and 2 passes over `h` per layer. Final norm fused into the LM-head prologue.
  4. **Fused GDN decode**: conv1d_decode (shift window, 4-tap conv, SiLU) + compute g = exp(-exp(A_log)·softplus(a+dt_bias)) and β = sigmoid(b) + L2-norm of q/k + delta-rule state update + output + gated RMSNorm with z — one kernel per layer. At b32 this kernel streams the 1.2 GB of state per step, so it must read/write each state tile exactly once (it is the critical kernel for decode_b32).
  5. **Gated RMSNorm as out-proj prologue** (norm is per 128-wide head, fits in a GEMV tile) — or keep fused into (4).
  6. **Attention**: q_norm/k_norm + partial RoPE + KV-cache write in one kernel (cos/sin from device position); decode attention as a split-K (flash-decoding) Triton kernel reading `seq_len` from device memory (needed for graphs anyway); sigmoid output gate fused into the o-proj prologue.
  7. **Drop `.contiguous()` copies** by producing layouts your kernels want directly.
- Prefill attention (6 layers, T up to 4096): check which SDPA backend actually runs on T4 with bf16 + `enable_gqa=True` (`torch.backends.cuda.can_use_flash_attention / can_use_efficient_attention` with debug); if it falls back to math, it materializes [B, heads, T, T] scores — a large prefill cost at T=4096. Options: fp16 inputs + memory-efficient backend with K/V expanded for GQA, or a Triton flash-attention kernel (Triton tutorial 06 is a starting point; credit it).
- At decode b1 most of these are memory-trivial; their value is fewer kernels (graph replay cost and per-kernel ramp/tail bubbles). At prefill they save full-activation memory passes (e.g. [4096, 7168] tensors).

### Gaps
- Unverified whether PyTorch's flash SDPA backend supports sm_75 in the evaluation PyTorch version, and whether `enable_gqa=True` forces the math backend on T4 — must be checked on Kaggle.
- No published fusion results for Gated DeltaNet hybrids specifically (flash-linear-attention has fused GDN kernels; not researched here — separate topic).

---

## Q7. Prefill-side: last-token logits only, memory/OOM at B×T up to 64×4096

### Takeaway
The baseline already computes the LM head only for the last position, so that idea is not a new gain (keep it). The prefill wins are fp16 tensor-core GEMMs (Q5), fused/flash attention (Q6), a fast chunked gdn_prefill (Part 1), and projection concatenation. The main prefill *risk* is OOM at the 64×4096 corner (262k tokens): process prefill in token/batch chunks, carrying GDN state/conv state and KV cache across chunks.

### Cited Findings
- Baseline `forward` slices `h = h[:, -1:]` before `F.linear(h, self.embed)` unless `all_logits`. — [gdnbench/model.py lines 113–117](../../gdnbench/model.py)
- Limits: batch up to 64, prompts up to 4096, 256 decode steps; evaluator holds base model and your backbone simultaneously; final scoring uses a private 1.5 GB weight copy. — [GDN_Kernel_Challenge.pdf §4.1](../../GDN_Kernel_Challenge.pdf); [gdnbench/settings.py](../../gdnbench/settings.py)
- gpt-fast prefill takes all positions through the model and samples from `logits[:, -1]`; prefill compilation is optional (`--compile_prefill`, "will increase compilation times"). — [gpt-fast generate.py](https://raw.githubusercontent.com/pytorch-labs/gpt-fast/main/generate.py); [gpt-fast README](https://github.com/pytorch-labs/gpt-fast)

### Inferences
- Memory at B=64, T=4096 (262,144 tokens): one [tokens, 3584] fp16 MLP intermediate ≈ 1.9 GB; concatenated gate+up output ≈ 3.8 GB; GDN in-proj output [tokens, 8224] ≈ 4.3 GB; plus the evaluator's base model also running its own prefill at some point. Unchunked this can OOM a 16 GB T4 next to the base model. Chunk the prefill along T (e.g. ≤8k–16k tokens per chunk): GDN layers carry recurrent state + conv state between chunks (the chunked delta-rule kernel already supports an initial state), attention layers append to the preallocated KV cache and attend to all previous positions. Chunking per layer (MLP only) is the simpler first step since the MLP is position-wise.
- Return fp32 logits from prefill too (Q4 bonus margin).
- Prefill graphs: not worth it (T varies 1–4096; GPU-bound at the scored sizes).
- At `prefill_b8_t512` the 6 attention layers are cheap (T=512); at `prefill_b1_t4096`, attention is O(T²) and matters more — Q6 backend check is important there.

### Gaps
- Exact attention dims (n_kv_heads, head_dim) were not checked here, so KV-cache sizes are given as formulas only.
- Peak memory of the evaluator's base model during its own prefill at 64×4096 is unknown.

---

## Q8. Ranked list of whole-model optimizations (expected gain, accuracy risk) and ideas that do NOT fit

### Takeaway
Order of work: (1) CUDA-graph decode with static caches and graph-safe attention; (2) fp16 tensor-core GEMMs on T4 (GPU-conditional); (3) projection concat + elementwise fusions; (4) fused GDN decode kernel; (5) attention kernels; (6) weight-only INT8 (non-LM-head first); (7) chunked prefill for memory safety; (8) persistent/megakernel only if time remains. LLM.int8(), FP8, INT4, SmoothQuant static W8A8, torch.compile with global config, and speculative decoding do not fit.

### Cited Findings
- Launch overhead (~1.3–2.1 µs/kernel on H100) and inter-kernel bubbles cap kernel-based decode; megakernel gets 78% vs ≤50% bandwidth. — [Hazy Research](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Graph replay "skips all layers of argument setup and kernel dispatch"; requires static shapes/addresses. — [PyTorch CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html)
- Weight-only int8 gave 1.48x and int4 1.88x tokens/s on Llama-2-7B decode with torch.compile. — [gpt-fast](https://github.com/pytorch-labs/gpt-fast)
- LLM.int8() is 0.20x at d=1024. — [LLM.int8() Table 5](https://arxiv.org/abs/2208.07339)
- SmoothQuant W8A8: ≤1.56x on 13B–530B models on A100; O3 can cost ~1% accuracy. — [SmoothQuant](https://arxiv.org/abs/2211.10438)
- bf16 on T4 has no tensor-core path; fp16 ~4.3x faster in one measured workload. — [earino blog](https://earino.github.io/applied-deep-learning/site/blog/05_bf16_on_t4.html)
- Accuracy margin ~1.1 pp above the 98% gate for exact implementations; fp32 logits give 100%. — [GDN_Kernel_Challenge.pdf §4.3](../../GDN_Kernel_Challenge.pdf)

### Inferences
Ranked list (gains are estimates for T4; verify each with `evaluate.py --e2e-only` and `profile_slots.py`):

| # | Optimization | Scenarios helped | Expected gain (estimate) | Accuracy risk | Effort |
|---|---|---|---|---|---|
| 1 | Whole decode step in one `torch.cuda.CUDAGraph` per batch size (static ids/logits/pos buffers, preallocated KV/conv/SSM state written by prefill, device-side RoPE position, graph-safe decode attention, clone logits on return) | decode b1 (huge), decode b32 (moderate) | decode b1: ~39 ms → roughly 8–12 ms before further fusion (removes Python + launch overhead; floor ≈ 5–7 ms) | None (same kernels, bit-identical) | Medium |
| 2 | fp16 weights + fp16 tensor-core GEMMs with fp32 accumulate on sm_75 (choose by compute capability; bf16 elsewhere); residual/norms fp32 | both prefills (large), decode b32 LM head | Possibly 2–4x on GEMM time in prefill (bf16 path lacks tensor cores) | Low (watch SwiGLU/residual overflow; tiny weights → subnormal) | Low |
| 3 | Concat in-projections (GDN 4→1, attn 3→1, MLP gate+up 2→1) + fused SiLU·mul + fused residual-add+RMSNorm + drop `.contiguous()` copies | all | Fewer kernels (~40% of launches) and fewer activation passes; 10–30% after graphs | None | Low–medium |
| 4 | Fused GDN decode kernel (conv + gates + L2 norm + delta update + gated RMSNorm), state read/written once | decode b32 (critical: ~1.2 GB state traffic/step), decode b1 | Approaches state-bandwidth floor; most of b32 time | None (keep fp32 state) | Medium (Part 1 kernels reused) |
| 5 | Graph-safe Triton flash-decoding attention (device seq_len), fused q/k norm + RoPE + KV write; prefill flash attention if SDPA falls back to math on T4 | decode (enables #1), prefill b1 t4096 | Enabler for #1; prefill gain depends on SDPA backend actually used | None–low | Medium |
| 6 | Weight-only INT8 (per-channel or group-128 scales, Triton dequant GEMV/GEMM) on MLP + projections | decode b1 (~up to 1.5–1.9x on weight time), decode b32 (~1.2–1.4x) | ~0.75 GB fewer bytes/step | Low–medium; LM head INT8 medium–high | Medium |
| 7 | Return fp32 logits (fp32-accumulated LM head) | accuracy margin | 0 speed; buys back margin (fp32 logits = 100% tie-aware in spec calibration) | Reduces risk | Trivial |
| 8 | Chunked prefill (by tokens/batch) carrying GDN/conv state and KV cache | robustness at 64×4096 | Prevents OOM (hard gate) | None | Low–medium |
| 9 | Persistent per-layer kernels / megakernel | decode b1 | Maybe a further 10–30% after #1–#4 | None | Very high |

Ideas that do NOT fit (and why):
- **LLM.int8()** — speed tool for ≥6.7B models only; 0.20x at d=1024 in the authors' own table; outlier decomposition adds kernels.
- **SmoothQuant static W8A8 (O3)** — needs calibration data (risk of being seen as tuned to eval data if calibrated on dev set), ~1% accuracy loss reported even on big models vs our ~1.1 pp margin, gains only compute-bound prefill, requires INT8 GEMM kernels on sm_75 that are unverified in Triton. Dynamic per-token O1 is a "maybe later" only if fp16 prefill is still the bottleneck.
- **FP8 / INT4 / NF4** — T4 has no FP8; INT4 too lossy for a 0.8B model with this margin.
- **Quantizing or bf16-storing the GDN fp32 state** — halves the b32 state traffic but recurrent error accumulates over up to 4352 steps; base model is fp32 state → high risk.
- **torch.compile with `torch._inductor.config` tweaks** (gpt-fast style) — mutates process-global module config (Rule 4); bf16 not natively compiled on T4; recompiles with variable B/T; lazy compile inside timed calls. Plain `torch.compile(..., mode="reduce-overhead")` without global config is legal but offers nothing over a manual graph + Triton kernels and is harder to explain.
- **Speculative decoding / multi-token tricks** — the API is teacher-forced one-token-per-step `decode([B])` returning logits; there is nothing to speculate.
- **Caching logits/prefix states across calls** — explicitly disqualifying.
- **Skipping layers/pruning-by-skipping** — explicitly forbidden ("skip layers or tokens"); dropping one layer gives 43% agreement anyway.
- **Full Hazy-style megakernel** — allowed but out of scope for the timeline and unknown final GPU.

### Gaps
- All gain numbers above are estimates from bandwidth/FLOP arithmetic and published results on other GPUs/models; none were measured on T4 with this model in this research.
- The final evaluation GPU is unannounced; if it is Ampere or newer, #2 (fp16) gives no speedup and bf16 tensor cores / FlashAttention-2 become available, while INT8 weight-only and graphs still apply.
