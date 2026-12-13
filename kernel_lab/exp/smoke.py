import sys, os
sys.path[:0] = [os.getcwd(), "kernel_lab", "kernel_lab/exp"]
import triton
triton.autotune_orig = triton.autotune
import variants, ranges
for n, s in dict(s32=variants.SCAN32, is32=variants.SCAN32 + variants.INV32, fp16=variants.FP16).items():
    m = variants.make(n, s)
    for k in ("gdn_prefill_inv_kernel", "gdn_prefill_prep_kernel", "gdn_prefill_scan_kernel"): getattr(m, k).configs[:] = getattr(m, k).configs[:1]
    ranges.run(n, m.gdn_prefill)
