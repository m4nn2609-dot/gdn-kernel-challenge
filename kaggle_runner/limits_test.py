"""Dev script (not part of the submission), T4 only: the limits the rules require (batch 1-64, prompt 1-4096, up to 256
decode steps), sliced prefill against the base model, memory after many shape changes, then the full e2e evaluation."""
import os
import subprocess
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")      # as evaluate.py does
sys.path.insert(0, os.getcwd())
import torch  # noqa: E402

from gdnbench import baseline_slots, load_dims, load_submission, model_path  # noqa: E402
from gdnbench.backbone import SlotBackbone  # noqa: E402
from gdnbench.e2e_bench import _compare, eval_token_ids  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

torch.set_grad_enabled(False)
QUICK = "--quick" in sys.argv                                   # small shapes only, to check this script locally
path = model_path()
d, W = load_dims(path), load_weights(path)
text = eval_token_ids(1, 1068)[0]


def tokens(B, n):                                               # real text, repeated; every row starts somewhere else
    start = torch.arange(B, device="cuda")[:, None] * 131
    return text[(start + torch.arange(n, device="cuda")[None]) % len(text)]


def gb():
    return torch.cuda.memory_allocated() / 1e9


base = SlotBackbone(W, d, baseline_slots())
mine = load_submission("my_submission").backbone(dict(W), d)
print("--- against the base model (more than 16384 prompt tokens = prefill runs in slices)", flush=True)
for B, T, D in [(2, 40, 4)] if QUICK else [(1, 4096, 6), (8, 2100, 4), (33, 500, 6), (64, 300, 4)]:
    t0, hit, kls, fin = time.time(), [], [], True
    try:
        ids = tokens(B, T + D)
        for j in range(D):
            if j == 0:
                lb, lm = base.prefill(ids[:, :T], T + D), mine.prefill(ids[:, :T], T + D)
            else:
                lb, lm = base.decode(ids[:, T + j - 1]), mine.decode(ids[:, T + j - 1])
            a, _, k, f = _compare(lb, lm, d.vocab)
            hit.append(a); kls.append(k); fin &= f
        hit, kls = torch.stack(hit).float(), torch.stack(kls)
        print(f"B={B} T={T} D={D}: top1 {hit.mean():.4f}  kl prefill {kls[0].mean():.2e}  decode {kls[1:].mean():.2e}  "
              f"max {kls.max():.2e}  finite {fin}  ({time.time() - t0:.0f}s)", flush=True)
    except Exception as ex:  # noqa: BLE001
        print(f"B={B} T={T} D={D} FAILED: {type(ex).__name__}: {str(ex)[:300]}", flush=True)
    base.cache = None
del base, W
torch.cuda.empty_cache()

print("--- our Backbone alone, with every decode step", flush=True)
for B, T, D in [(2, 1, 20), (1, 40, 20)] if QUICK else [(64, 4096, 256), (64, 1, 256), (1, 4096, 256), (1, 1, 256), (64, 4096, 256)]:
    t0 = time.time()
    try:
        torch.cuda.reset_peak_memory_stats()
        ids = tokens(B, T + D)
        ok = torch.isfinite(mine.prefill(ids[:, :T], T + D)).all()
        t1 = time.time()
        for j in range(D):
            ok &= torch.isfinite(mine.decode(ids[:, T + j])).all()
        print(f"B={B} T={T} D={D}: finite {bool(ok)}  peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB  "
              f"prefill {t1 - t0:.1f}s  decode {time.time() - t1:.1f}s", flush=True)
    except Exception as ex:  # noqa: BLE001
        print(f"B={B} T={T} D={D} FAILED: {type(ex).__name__}: {str(ex)[:300]}", flush=True)

print("--- memory after many shape changes (must not keep growing)", flush=True)
for r in range(3):
    for B, T in [(1, 64), (4, 128), (2, 64)]:
        ids = tokens(B, T + 8)
        mine.prefill(ids[:, :T], T + 8)
        for j in range(8):
            mine.decode(ids[:, T + j])
    print(f"round {r}: allocated {gb():.3f} GB, reserved {torch.cuda.memory_reserved() / 1e9:.3f} GB", flush=True)

if not QUICK:
    del mine
    torch.cuda.empty_cache()
    r = subprocess.run([sys.executable, "-u", "evaluate.py", "my_submission", "--e2e-only"])
    print("evaluate.py exit code:", r.returncode, flush=True)
