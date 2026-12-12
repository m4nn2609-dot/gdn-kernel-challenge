import sys; sys.path[:0] = ["kernel_lab/exp", "kernel_lab"]
from offline import comp
import rec2, convd
T = dict(qkv_ptr="pbf16", s_ptr="pf32", o_ptr="pbf16", state_ptr="pf32", B="i32", T="i32")
for ro, co, r2, ci in [(4,8,4,4),(4,8,4,2),(8,4,2,2)]:
    comp(rec2.rec2_kernel, T, dict(H=16, D=128, RO=ro, CO=co, R2=r2, CI=ci, PF=True, WIDE=True), 1, label=f"rec2 {ro}x{co} {r2*8}x{ci}")
TC = dict(x_ptr="pi16", state_ptr="pi64", w_ptr="pi64", B="i32", C="i32")
for dt in ("pbf16", "pf16"):
    for b, w in [(64,1),(256,2)]:
        comp(convd.packed_kernel.fn if hasattr(convd.packed_kernel, "fn") else convd.packed_kernel, dict(TC, y_ptr=dt), dict(BLOCK=b), w, label=f"conv packed {dt} {b} w{w}", div=("C",), hot=30)
