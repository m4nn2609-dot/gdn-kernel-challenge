"""Both matmul types of gdn_prefill against the reference (the fp32 path is what a T4 uses), also out-of-range inputs."""
import sys, os
sys.path[:0] = [os.getcwd(), "kernel_lab", "kernel_lab/exp"]
import torch, solution, ranges
torch.set_grad_enabled(False)
ranges.run("16-bit", solution.gdn_prefill)
real = torch.cuda.get_device_capability
class Cuda7:                                       # only solution.py sees this fake "old GPU"
    def __getattr__(self, n): return (lambda *a: (7, 5)) if n == "get_device_capability" else getattr(torch.cuda, n)
class Torch7:
    cuda = Cuda7()
    def __getattr__(self, n): return getattr(torch, n)
solution.torch = Torch7()
ranges.run("fp32", solution.gdn_prefill)
