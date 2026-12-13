"""Accuracy of a Backbone folder vs the base model, one model in memory at a time (fits a 4 GB GPU).
Usage: acc8.py <folder> ...   Test set: the official dev set's batch-1 and batch-2+ batches, plus batch-1 windows of eval_tokens."""
import os, sys, time
sys.path.insert(0, os.getcwd())
import torch
from gdnbench import baseline_slots, load_dims, load_submission, model_path
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import _compare, eval_token_ids, load_test_set
from gdnbench.weights import load_weights
torch.set_grad_enabled(False)
path = model_path(); d = load_dims(path)
sets = {"dev, batch 1": [b for b in load_test_set() if len(b[0]) == 1], "dev, batch 2+": [b for b in load_test_set() if len(b[0]) > 1]}
ids = eval_token_ids(4, 384)
if os.environ.get("ONLY_B1"): sets.pop("dev, batch 2+")
sets["eval text, batch 1"] = [(ids[i:i + 1, :128], ids[i:i + 1, 128:]) for i in range(4)]
def run(bb):
    out = {}
    for n, s in sets.items():
        out[n] = []
        for p, c in s:
            T, D = p.shape[1], c.shape[1]
            out[n].append(bb.prefill(p, T + D).cpu())
            for j in range(D - 1): out[n].append(bb.decode(c[:, j]).cpu())
            if isinstance(bb, SlotBackbone): bb.cache = None
            torch.cuda.empty_cache()
    return out
t0 = time.time(); base = SlotBackbone(load_weights(path), d, baseline_slots()); ref = run(base); del base; torch.cuda.empty_cache()
print(f"base done {time.time() - t0:.0f}s", flush=True)
for folder in sys.argv[1:]:
    for m in ("fast_backbone", "solution"): sys.modules.pop(m, None)
    sys.path[:] = [p for p in sys.path if "my_submission" not in p and "int8" not in p]
    mine = load_submission(folder).backbone(load_weights(path), d); torch.cuda.empty_cache()
    print(f"--- {folder}: {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)
    got = run(mine)
    for n in sets:
        r = [_compare(a.cuda(), b.cuda(), d.vocab) for a, b in zip(ref[n], got[n])]
        top, st, kl = (torch.cat([x[i] for x in r]).float() for i in range(3))
        print(f"{n:<20} {len(top):5d} positions  top-1 {top.mean():.4f} ({int((top == 0).sum())} wrong)  strict {st.mean():.4f}  KL mean {kl.mean():.2e} max {kl.max():.2e}  finite {all(x[3] for x in r)}", flush=True)
    del mine, got; torch.cuda.empty_cache()
