"""Dev script (not part of the submission): does the CUDA graph give the same logits as eager decode, and how much
faster is it? Uses random weights in the model's real shapes, so only config.json is needed (no model download).
Run:  .venv-gpu/Scripts/python.exe kaggle_runner/graph_test.py"""
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import torch  # noqa: E402

from gdnbench import load_dims, load_submission  # noqa: E402

torch.set_grad_enabled(False)
torch.manual_seed(0)
d = load_dims(os.environ.get("GDN_MODEL_PATH", "models/Qwen3.5-0.8B"))


def rnd(*s, scale=0.02):
    return (torch.randn(*s, device="cuda") * scale).to(torch.bfloat16)


W = {"embed_tokens.weight": rnd(d.vocab, d.hidden), "norm.weight": rnd(d.hidden)}
HD = d.lin_heads * d.lin_dv
for i, t in enumerate(d.layer_types):
    p = f"layers.{i}."
    W.update({p + "input_layernorm.weight": rnd(d.hidden), p + "post_attention_layernorm.weight": rnd(d.hidden),
              p + "mlp.gate_proj.weight": rnd(d.intermediate, d.hidden), p + "mlp.up_proj.weight": rnd(d.intermediate, d.hidden),
              p + "mlp.down_proj.weight": rnd(d.hidden, d.intermediate)})
    if t == "linear_attention":
        q = p + "linear_attn."
        W.update({q + "in_proj_qkv.weight": rnd(d.conv_dim, d.hidden), q + "in_proj_z.weight": rnd(HD, d.hidden),
                  q + "in_proj_b.weight": rnd(d.lin_heads, d.hidden), q + "in_proj_a.weight": rnd(d.lin_heads, d.hidden),
                  q + "out_proj.weight": rnd(d.hidden, HD), q + "conv1d.weight": rnd(d.conv_dim, 1, d.conv_k, scale=0.5),
                  q + "A_log": rnd(d.lin_heads, scale=1.0), q + "dt_bias": rnd(d.lin_heads, scale=1.0),
                  q + "norm.weight": rnd(d.lin_dv) + 1})
    else:
        q, kv = p + "self_attn.", d.n_kv_heads * d.head_dim
        W.update({q + "q_proj.weight": rnd(2 * d.n_heads * d.head_dim, d.hidden), q + "k_proj.weight": rnd(kv, d.hidden),
                  q + "v_proj.weight": rnd(kv, d.hidden), q + "o_proj.weight": rnd(d.hidden, d.n_heads * d.head_dim),
                  q + "q_norm.weight": rnd(d.head_dim), q + "k_norm.weight": rnd(d.head_dim)})
m = load_submission("my_submission").backbone(W, d)
torch.cuda.empty_cache()
print(f"{torch.cuda.get_device_name(0)}, {torch.cuda.memory_allocated() / 1e9:.2f} GB used", flush=True)


def run(ids, T, D, graph):
    out = [m.prefill(ids[:, :T], T + D)]
    for j in range(D):
        if graph:
            out.append(m.decode(ids[:, T + j]))
        else:                                                    # the same step without decode()'s graph logic
            m.st.ids.copy_(ids[:, T + j])
            out.append(m._step(m.st))
    return torch.stack(out), int(m.st.pos)


for B, T, D in [(1, 5, 12), (2, 37, 12), (1, 5, 12)]:            # batch size changes, then back to the first one
    t0 = time.time()
    ids = torch.randint(0, d.vocab, (B, T + D), device="cuda")
    e, pe = run(ids, T, D, False)
    g, pg = run(ids, T, D, True)
    g2, _ = run(ids, T, D, True)                                 # second batch on an already recorded graph
    print(f"B={B} T={T:<3} finite {bool(torch.isfinite(g).all())}  positions {pe}/{pg} (want {T + D})  "
          f"max |graph-eager| {(g - e).abs().max():.1e} of |logit| {e.abs().max():.1f}  "
          f"reused graph {(g2 - e).abs().max():.1e}  ({time.time() - t0:.0f}s)", flush=True)

for B in (1, 2):
    ids, ms = torch.randint(0, d.vocab, (B, 64 + 48), device="cuda"), {}
    for graph in (False, True):
        m.prefill(ids[:, :64], 64 + 48)
        step = (lambda: m.decode(ids[:, 0])) if graph else (lambda: m._step(m.st))
        for _ in range(8):
            step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(32):
            step()
        torch.cuda.synchronize()
        ms[graph] = (time.perf_counter() - t0) / 32 * 1e3
    print(f"decode b{B}: eager {ms[False]:.2f} ms  graph {ms[True]:.2f} ms  -> {ms[False] / ms[True]:.2f}x", flush=True)
