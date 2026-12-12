"""Dev script (not part of the submission): check the Backbone against the base model, small shapes first.
Local:   GDN_MODEL_PATH=models/Qwen3.5-0.8B .venv-gpu/Scripts/python.exe kaggle_runner/backbone_test.py
Covers odd prompt lengths, batch-size changes between calls and returning to an earlier batch size."""
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import torch  # noqa: E402

from gdnbench import baseline_slots, load_dims, load_submission, model_path  # noqa: E402
from gdnbench.backbone import SlotBackbone  # noqa: E402
from gdnbench.e2e_bench import _compare, eval_token_ids  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

torch.set_grad_enabled(False)
path = model_path()
d, W = load_dims(path), load_weights(path)
print(d, flush=True)
base = SlotBackbone(W, d, baseline_slots())
mine = load_submission("my_submission").backbone(dict(W), d)
print(f"loaded, {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)
cases = [(1, 1, 6), (1, 3, 6), (2, 5, 8), (1, 64, 8), (2, 100, 8), (1, 1, 6), (1, 300, 24)]
for B, T, D in cases:
    t0 = time.time()
    ids = eval_token_ids(B, T + D)
    hit, kls, fin = [], [], True
    for j in range(D):
        if j == 0:
            lb, lm = base.prefill(ids[:, :T], T + D), mine.prefill(ids[:, :T], T + D)
        else:
            lb, lm = base.decode(ids[:, T + j - 1]), mine.decode(ids[:, T + j - 1])
        a, _, k, f = _compare(lb, lm, d.vocab)
        hit.append(a); kls.append(k); fin &= f
    hit, kls = torch.stack(hit).float(), torch.stack(kls)
    print(f"B={B} T={T:<4} D={D:<3} top1 {hit.mean():.3f}  kl prefill {kls[0].mean():.2e}  kl decode {kls[1:].mean():.2e}"
          f"  finite {fin}  ({time.time() - t0:.1f}s)", flush=True)
    base.cache = None

if torch.cuda.get_device_properties(0).total_memory > 8e9:          # Kaggle only: biggest allowed batch, then the real e2e
    import subprocess
    del base
    torch.cuda.empty_cache()
    try:
        torch.cuda.reset_peak_memory_stats()
        ids = torch.randint(1000, 150000, (64, 4096), device="cuda")
        t0 = time.time()
        ok = bool(torch.isfinite(mine.prefill(ids, 4096 + 256)).all())
        for _ in range(4):
            ok &= bool(torch.isfinite(mine.decode(ids[:, 0])).all())
        print(f"B=64 T=4096: finite {ok}, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB "
              f"(incl. the base model's 1.5 GB of weights), {time.time() - t0:.1f}s", flush=True)
    except Exception as ex:  # noqa: BLE001
        print(f"B=64 T=4096 FAILED: {type(ex).__name__}: {str(ex)[:300]}", flush=True)
    del mine, W
    torch.cuda.empty_cache()
    r = subprocess.run([sys.executable, "-u", "evaluate.py", "my_submission", "--e2e-only"])
    print("evaluate.py exit code:", r.returncode, flush=True)
