import pathlib
p = pathlib.Path("kernel_lab/solution.py"); s = p.read_text(encoding="utf-8")
def r(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
r('''    configs=[triton.Config({"BLOCK_T": bt, "BLOCK_C": bc}, num_warps=w)
             for bt in (16, 32, 64)
             for bc in (64, 128, 256)
             for w in (4, 8)],''', '''    configs=[triton.Config({"BLOCK_T": bt, "BLOCK_C": bc}, num_warps=w)
             for bt, bc, w in ((16, 64, 4), (16, 128, 4), (16, 256, 8), (32, 64, 4), (32, 128, 4), (32, 256, 8))],''')
r('''    configs=[triton.Config({"BLOCK": blk}, num_warps=w)
             for blk in (64, 128, 256, 512, 1024)
             for w in (1, 2, 4, 8)],''', '''    configs=[triton.Config({"BLOCK": blk}, num_warps=w)
             for blk, w in ((64, 1), (128, 1), (256, 2), (512, 1), (512, 4), (1024, 2))],''')
r('''num_stages=1) for bd in (32, 64) for w in (2, 4)],''', '''num_stages=1) for bd, w in ((32, 2), (32, 4), (64, 4))],''')
r('''    configs=[triton.Config({"BV": bv}, num_warps=w, num_stages=1) for bv in (16, 32, 64) for w in (2, 4, 8)],''',
  '''    configs=[triton.Config({"BV": bv}, num_warps=w, num_stages=1)
             for bv, w in ((16, 4), (16, 8), (32, 2), (32, 4), (32, 8), (64, 4))],''')
r('''             for bv in (8, 16, 32, 64)
             for w in (1, 2, 4, 8)],              # 1 warp''', '''             for bv, w in ((8, 1), (16, 2), (32, 1), (32, 4), (64, 2), (64, 4))],   # 1 warp''')
r('''             for r in (1, 2, 4, 8, 16, 32)
             for w in (1, 2, 4, 8)],''', '''             for r, w in ((1, 1), (2, 1), (4, 1), (4, 2), (8, 2), (16, 4))],''')
p.write_text(s, encoding="utf-8", newline="\n")
q = pathlib.Path("kernel_lab/exp/run4.py"); t = q.read_text(encoding="utf-8")
def rq(a, b):
    global t
    assert t.count(a) == 1, a; t = t.replace(a, b)
rq('''"gdn_prefill_scan_kernel", pre + [(32, 128)], 6)''', '''"gdn_prefill_scan_kernel", pre + [(32, 128)], 6, configs=[C({"BV": b}, num_warps=w, num_stages=1) for b in (16, 32, 64) for w in (2, 4, 8)])''')
rq('''"conv1d_decode_kernel", B, 5)''', '''"conv1d_decode_kernel", B, 5, configs=[C({"BLOCK": b}, num_warps=w) for b in (64, 128, 256, 512, 1024) for w in (1, 2, 4, 8)])''')
rq('''"gdn_decode_kernel", B, 5)''', '''"gdn_decode_kernel", B, 5, configs=[C({"BV": b}, num_warps=w) for b in (8, 16, 32, 64) for w in (1, 2, 4, 8)])''')
rq('''65536, 262144], 5)''', '''65536, 262144], 5, configs=[C({"ROWS": r}, num_warps=w) for r in (1, 2, 4, 8, 16, 32) for w in (1, 2, 4, 8)])''')
q.write_text(t, encoding="utf-8")
