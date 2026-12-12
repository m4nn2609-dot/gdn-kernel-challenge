import sys; sys.path[:0] = ["kernel_lab/exp", "kernel_lab"]
from offline import comp
import rec3
T = dict(qkv_ptr="pbf16", s_ptr="pf32", o_ptr="pbf16", state_ptr="pf32", B="i32", T="i32", NP="i32", a_ptr="pbf16", b_ptr="pbf16", alog_ptr="pf32", dtb_ptr="pf32", scale="f32")
for ro, co, r2, ci in [(8,4,2,8),(8,4,2,4),(8,4,2,2),(16,2,1,8),(16,2,1,4)]:
    comp(rec3.rec3_kernel, T, dict(H=16, D=128, RO=ro, CO=co, R2=r2, CI=ci), 1, label=f"rec3 {ro}x{co} {r2*8}x{ci}", hot=9)
comp(rec3.stats3_kernel, T, dict(H=16, D=128, P=2), 1, label="stats3")
