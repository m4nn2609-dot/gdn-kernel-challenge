import sys; sys.path[:0] = ["kernel_lab/exp"]
from offline import comp
import rec, rec2
T = dict(qkv_ptr="pbf16", s_ptr="pf32", o_ptr="pbf16", state_ptr="pf32", B="i32", T="i32")
comp(rec.rec_kernel, T, dict(H=16, D=128, RI=16, CI=8, RO=8, CO=4, LAZY=False), 1, label="old rec 16x8")
comp(rec.rec_kernel, T, dict(H=16, D=128, RI=8, CI=4, RO=16, CO=2, LAZY=True), 1, label="old rec 8x4 16x2 lazy")
for ro, co, r2, ci, pf, wide in [(8,4,2,8,True,True),(8,4,2,8,False,True),(8,4,2,4,True,True),(16,2,1,8,True,True),(16,2,1,4,True,True)]:
    n = f"rec2 {ro}x{co} {r2*8}x{ci} pf={pf} wide={wide}"
    try: comp(rec2.rec2_kernel, T, dict(H=16, D=128, RO=ro, CO=co, R2=r2, CI=ci, PF=pf, WIDE=wide), 1, label=n, dump=f"{sys.argv[1]}/r2_{ro}_{co}_{r2}_{ci}_{int(wide)}")
    except Exception as e: print(n, "FAILED", str(e)[-600:])
