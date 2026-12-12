"""gdn_prefill on inputs that are valid bf16 but outside fp16's range (and ordinary fp16 inputs)."""
import sys, os
sys.path[:0] = [os.getcwd(), "kernel_lab", "kernel_lab/exp"]
import torch
from gdnbench import reference as REF
from try_rec import inputs, err
def scaled(shape, part, f, dt=torch.bfloat16):
    torch.manual_seed(3); x = list(inputs(*shape)); q = x[0].float(); HD = 2048
    i = "qkv".index(part) if part else 0
    if part: q[..., i*HD:(i+1)*HD] *= f
    x[0] = q.to(dt); x[1] = x[1].to(dt); x[2] = x[2].to(dt); return x
def run(name, fn):
    for part, f, dt in [("k",2e4,torch.bfloat16),("q",2e4,torch.bfloat16),("v",2e4,torch.bfloat16),("v",1e-6,torch.bfloat16),("k",1e-6,torch.bfloat16),(None,1,torch.bfloat16),(None,1,torch.float16)]:
        x = scaled((2, 300), part, f, dt); ro, rs = REF.gdn_prefill(*x); o, s = fn(*x)
        print(f"{name:<10} {part}*{f:<7g} {str(dt)[6:]:<9} o {err(o, ro)}  S {err(s, rs)}", flush=True)
if __name__ == "__main__":
    import solution, rec3, base_v4
    run("old v4", base_v4.gdn_prefill); run("chunked", solution.gdn_prefill); run("rec3", rec3.rec3_prefill)
