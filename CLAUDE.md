# CLAUDE.md — IICPC Winter AI Hackathon 2026, Track 2 (GPU Inference Optimisation)

## Who I am / how to help me
- I'm Mann. Talk casually and keep it short.
- I'm a beginner at GPUs/kernels. Explain from zero, using analogies, one step at a time.
- I want to write the code myself. Point me to the next step and explain concepts, but don't write my kernels for me unless I ask.
- The interviewers will grill me on every line. Make sure I understand *why* each thing works.

## The challenge: "Gated DeltaNet Kernel Challenge"
Make Qwen3.5-0.8B faster on GPU **without changing what it computes**. Full spec: `GDN_Kernel_Challenge.pdf`; code guide: `CODEBASE.md`.

- Model: 24 layers = 18 Gated DeltaNet (GDN) layers + 1 full-attention layer every 4th layer. Hidden 1024, MLP 3584, vocab 248,320. GDN: 16 heads, head dim 128, fixed 128×128 fp32 state per head. bf16 weights/activations.
- **Part 1 — kernels (40 pts):** write faster versions of 5 kernels: `conv1d_prefill`, `conv1d_decode`, `gdn_prefill`, `gdn_decode`, `gated_rmsnorm`. Each is checked against `gdnbench/reference.py` (rel L2 / max-rel tolerances; conv states must match exactly) and timed alone against the baseline. Score = speedup.
- **Part 2 — backbone (40 pts):** a `Backbone` class (`__init__`, `prefill`, `decode`) making the whole model fast (CUDA graphs, fusion, quantization, etc. allowed). Must reach **≥98% tie-aware top-1 agreement** with the base model on a hidden test set (and mean KL < 1e-2) — otherwise 0 points. Must support batch 1–64, prompt 1–4096, up to 256 decode steps without crashing/OOM.
- **Methodology (20 pts):** one-page PDF per optimized kernel (`docs/<kernel>.pdf`), `docs/backbone.pdf`, plus a final presentation. **I must write these myself — not AI.** An optimized kernel without its PDF is scored as baseline.

## Rules (breaking these = disqualification)
- No caching results between calls, no detecting benchmark/test inputs, nothing that only works for eval data.
- Don't change process-global state (TF32/matmul flags, allocator, env vars, device limits), don't monkey-patch torch/gdnbench, finish all work on the current stream before returning.
- Never modify `gdnbench/` or `evaluate.py`. All my code lives in my submission folder (`my_submission/`, copied from `submission_template/`).
- Existing libraries/code (e.g. flash-linear-attention) are allowed **only with credit**, and the docs must say what's mine vs borrowed. Extra deps go in `requirements.txt` (pip-installable).

## Setup
- Local: Windows + PyCharm, 4 GB GPU. Official Triton doesn't run on Windows → local is for editing (or WSL); use `--share-weights` for any local eval.
- Real runs + timing: Kaggle / Colab **T4 (16 GB)**. The final GPU will be announced by organizers — check before tuning tile/block sizes.
- Main language: Python + PyTorch + Triton. CUDA C++ only if needed.

## Useful commands
```
python evaluate.py --baseline
python evaluate.py my_submission --slots gdn_decode --kernels-only --quick
python evaluate.py my_submission --e2e-only --quick --share-weights
python profile_slots.py my_submission
```

## Timeline
Hackathon runs to ~29 Dec 2026. Progress check-in meet around Dec 10–12.

## Plan (learning order)
PyTorch basics → Triton tutorials (vector add, fused softmax) → `gated_rmsnorm` & conv kernels → `gdn_decode` → `gdn_prefill` (chunked delta rule, the hard one) → Part 2 backbone (CUDA graphs first).
