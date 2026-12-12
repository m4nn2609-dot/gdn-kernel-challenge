import sys; sys.path[:0] = ["kernel_lab/exp"]
from offline import comp
import rec
T = dict(qkv_ptr="pbf16", s_ptr="pf32", o_ptr="pbf16", state_ptr="pf32", B="i32", T="i32")
for ri, ci, ro, co, lz, nw in [(16,8,8,4,True,1),(16,8,8,4,False,1),(8,4,16,2,False,1)]:
    comp(rec.rec_kernel, T, dict(H=16, D=128, RI=ri, CI=ci, RO=ro, CO=co, LAZY=lz), nw, label=f"rec {ri}x{ci} {ro}x{co} lazy={lz} w{nw}", dump=sys.argv[1] + f"/rec_{ri}_{ci}_{int(lz)}")
