"""backbone_test.py, but with the prefill path a T4 takes (token by token) forced on a newer GPU."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import gdnbench
load = gdnbench.load_submission
def forced(path):
    sub = load(path)
    g = sub.slots.gdn_prefill.__globals__ if hasattr(sub, "slots") else sub.backbone.__init__.__globals__
    g["_prefill_chunked"] = g["_prefill_steps"]; print("forced the token-by-token prefill", flush=True)
    return sub
gdnbench.load_submission = forced
exec(compile(open("kaggle_runner/backbone_test.py", encoding="utf-8").read(), "backbone_test.py", "exec"))
