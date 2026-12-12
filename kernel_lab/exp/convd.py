"""conv1d_decode variant: each channel's 4 x 16-bit state is ONE 64-bit word; shifting the window = one integer shift."""
try:
    import torch
except ImportError:          # compile-only use on the laptop
    torch = None
import triton
import triton.language as tl


@triton.jit
def _unpack(word, j: tl.constexpr, dt: tl.constexpr):
    """value j (0 = oldest) of a packed window, as fp32: move it to the low 16 bits, reinterpret the bits."""
    return (word >> (16 * j)).to(tl.int16).to(dt, bitcast=True).to(tl.float32)


@triton.autotune(configs=[triton.Config({"BLOCK": b}, num_warps=w) for b in (32, 64, 128, 256, 512) for w in (1, 2, 4)],
                 key=["B"], restore_value=["state_ptr"])
@triton.jit
def packed_kernel(x_ptr, state_ptr, w_ptr, y_ptr, B, C, BLOCK: tl.constexpr):
    dt: tl.constexpr = y_ptr.dtype.element_ty
    b = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < C
    old = tl.load(state_ptr + b * C + c, mask=m, other=0)                # int64: x[t-4..t-1]
    x = tl.load(x_ptr + b * C + c, mask=m, other=0)                      # raw 16 bits of the new input
    w = tl.load(w_ptr + c, mask=m, other=0)                              # int64: w[c, 0..3]
    lo = (old.to(tl.uint64) >> 16)
    new = (lo | (x.to(tl.int64) << 48).to(tl.uint64)).to(tl.int64)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for j in tl.static_range(4):
        acc += _unpack(new, j, dt) * _unpack(w, j, dt)
    tl.store(state_ptr + b * C + c, new, mask=m)
    tl.store(y_ptr + b * C + c, (acc * tl.sigmoid(acc)).to(dt), mask=m)


def conv1d_decode(x, conv_state, weight):
    B, C = x.shape
    y = torch.empty_like(x)
    packed_kernel[lambda meta: (B, triton.cdiv(C, meta["BLOCK"]))](
        x.view(torch.int16), conv_state.view(torch.int64), weight.view(torch.int64), y, B, C)
    return y
