"""Part 2: the fast Qwen3.5-0.8B backbone (contract: GDN_Kernel_Challenge.pdf, section 4).

What is different from the organizers' pipeline (gdnbench/model.py); the math is the same:
  1. Matmuls run in fp16 instead of bf16. Turing GPUs (T4) have tensor cores for fp16 but not for bf16, and on newer
     GPUs both are equally fast. The residual stream and all norms stay in fp32, so nothing accumulates in fp16.
  2. Projections that read the same input are one matmul: qkv+z+b+a, q+k+v, gate+up.
  3. Small steps between matmuls are fused Triton kernels: "residual add + RMSNorm" and "silu(gate) * up".
  4. One decode step is recorded once as a CUDA graph and then replayed, so Python and per-kernel launch cost vanish.
     A graph needs fixed addresses, so the KV cache, conv state, delta-rule state, position and token ids live in
     preallocated buffers (DecodeState). The graph stores WHAT to run, never results: every replay recomputes all.
  5. One vector at a time (decode with batch 1) uses 8-bit copies of the weights: there the time goes into reading the
     weights from memory, and 8 bits are half the bytes of fp16. With more vectors per step, fp16 matmuls are faster.
  6. Big prefills run in slices of the batch, so batch 64 x 4096 tokens fits in memory.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

FP16 = torch.float16
PREFILL_TOKENS = 16384          # at most this many tokens (batch x length) go through the layers at once
CAP_STEP = 64                   # KV-cache length is rounded up to a multiple of this
GROUP = 32                      # 8-bit weights: this many neighbouring weights of a row share one scale


# ---------------------------------------------------------------- fused kernels between the matmuls
@triton.jit
def add_rmsnorm_kernel(h_ptr, x_ptr, w_ptr, y_ptr, N, eps,
                       D: tl.constexpr, ROWS: tl.constexpr, ADD: tl.constexpr):
    """h += x (fp32 residual, in place; skipped if not ADD), then y = h / rms(h) * (1 + w) in fp16.
    One program = ROWS full rows, because the mean needs the whole row."""
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, D)
    off = r[:, None] * D + c[None, :]
    m = r[:, None] < N
    h = tl.load(h_ptr + off, mask=m, other=0.0)
    if ADD:
        h += tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
        tl.store(h_ptr + off, h, mask=m)
    inv_rms = tl.rsqrt(tl.sum(h * h, axis=1) / D + eps)
    w = tl.load(w_ptr + c)
    tl.store(y_ptr + off, (h * inv_rms[:, None] * (1.0 + w[None, :])).to(tl.float16), mask=m)


@triton.jit
def silu_mul_kernel(gu_ptr, y_ptr, N, M: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
    """y = silu(gate) * up, where each input row is [gate (M) | up (M)]. Clamped to the fp16 range: no inf."""
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.program_id(1) * COLS + tl.arange(0, COLS)
    m = (r[:, None] < N) & (c[None, :] < M)
    src = gu_ptr + r[:, None].to(tl.int64) * (2 * M) + c[None, :]
    g = tl.load(src, mask=m, other=0.0).to(tl.float32)
    u = tl.load(src + M, mask=m, other=0.0).to(tl.float32)
    y = tl.minimum(tl.maximum(g * tl.sigmoid(g) * u, -65504.0), 65504.0)
    tl.store(y_ptr + r[:, None].to(tl.int64) * M + c[None, :], y.to(tl.float16), mask=m)


@triton.jit
def int8_matvec_kernel(x_ptr, q_ptr, s_ptr, y_ptr, C: tl.constexpr, STRIP: tl.constexpr, GROUP: tl.constexpr):
    """y = W x, where W[r, c] = q[r, c] * s[r, c // GROUP]. One program = one row of W = one number of y.
    The row is read in strips of STRIP columns: a tile must be a power of 2, and one matrix has 3584 = 7 * 512 columns."""
    r = tl.program_id(0)
    g = tl.arange(0, STRIP // GROUP)                                            # the groups of a strip
    c = g[:, None] * GROUP + tl.arange(0, GROUP)[None, :]                       # [groups, GROUP] the columns of a strip
    y = 0.0
    for start in tl.static_range(0, C, STRIP):
        q = tl.load(q_ptr + r * C + start + c).to(tl.float32)
        x = tl.load(x_ptr + start + c).to(tl.float32)
        s = tl.load(s_ptr + (r * C + start) // GROUP + g).to(tl.float32)
        y += tl.sum(tl.sum(q * x, axis=1) * s, axis=0)                          # multiply by the scale once per group
    tl.store(y_ptr + r, y.to(tl.float16))


class Linear:
    """y = x W^T. Keeps W in fp16 (for matmuls) and in 8 bits (for one vector at a time).
    8 bits: every 32 neighbouring weights share one scale = their biggest absolute value / 127, and each weight is stored
    as the nearest whole number of scales, -127..127. (The common per-group scheme, as in llama.cpp's Q8_0.)"""

    def __init__(self, W):
        R, C = W.shape
        self.W = W
        self.q = torch.empty(R, C, dtype=torch.int8, device=W.device)
        self.s = torch.empty(R, C // GROUP, dtype=torch.bfloat16, device=W.device)     # bf16: tiny scales don't underflow
        for i in range(0, R, 16384):                                                   # in pieces, to save memory
            w = W[i:i + 16384].float().view(-1, C // GROUP, GROUP)
            s = (w.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-30).to(torch.bfloat16)      # biggest weight -> +-127
            self.s[i:i + 16384] = s[..., 0]
            self.q[i:i + 16384] = (w / s.float()).round().clamp(-127, 127).to(torch.int8).view(-1, C)

    def __call__(self, x):
        R, C = self.W.shape
        if x.numel() != C:
            return F.linear(x, self.W)
        y = torch.empty(*x.shape[:-1], R, device=x.device, dtype=FP16)
        int8_matvec_kernel[(R,)](x, self.q, self.s, y, C=C, STRIP=512, GROUP=GROUP, num_warps=1)
        return y


def add_rmsnorm(h, x, w, eps):
    """h [B,T,D] fp32 (updated in place if x is given), x [B,T,D] fp16 or None, w [D] fp32 -> y [B,T,D] fp16."""
    N, D = h.shape[0] * h.shape[1], h.shape[2]
    y = torch.empty(h.shape, device=h.device, dtype=FP16)
    rows = 1 if N < 256 else 4
    add_rmsnorm_kernel[(triton.cdiv(N, rows),)](h, y if x is None else x, w, y, N, eps,
                                                D=D, ROWS=rows, ADD=x is not None, num_warps=4)
    return y


def silu_mul(gu):
    """gu [B,T,2M] fp16 -> silu(first half) * second half, [B,T,M] fp16."""
    B, T, M2 = gu.shape
    N, M = B * T, M2 // 2
    y = torch.empty(B, T, M, device=gu.device, dtype=FP16)
    rows, cols = (1, 256) if N < 256 else (8, 512)
    silu_mul_kernel[(triton.cdiv(N, rows), triton.cdiv(M, cols))](gu, y, N, M=M, ROWS=rows, COLS=cols, num_warps=4)
    return y


# ---------------------------------------------------------------- small helpers
def norm32(x, w, eps):
    """Zero-centred RMSNorm in fp32 (w is already 1 + weight)."""
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w


def rope(x, cos, sin):
    """Rotary embedding on the first cos.shape[-1] channels of x [..., T, head_dim]."""
    rd = cos.shape[-1]
    r, rest = x[..., :rd], x[..., rd:]
    a, b = r.chunk(2, dim=-1)
    return torch.cat((r * cos + torch.cat((-b, a), dim=-1) * sin, rest), dim=-1)


class DecodeState:
    """Everything that lives between calls for one batch, at fixed addresses (that is what the graph records)."""

    def __init__(self, B, cap, d, dev):
        self.B, self.cap = B, cap
        self.ids = torch.zeros(B, dtype=torch.int64, device=dev)
        self.pos = torch.zeros(1, dtype=torch.int64, device=dev)            # position of the next token, on the GPU
        self.slots = torch.arange(cap, device=dev)
        self.conv = {i: torch.empty(B, d.conv_dim, d.conv_k, device=dev, dtype=FP16) for i in d.gdn_layers}
        self.ssm = {i: torch.empty(B, d.lin_heads, d.lin_dk, d.lin_dv, device=dev) for i in d.gdn_layers}
        self.k = {i: torch.zeros(B, d.n_kv_heads, cap, d.head_dim, device=dev, dtype=FP16) for i in d.attn_layers}
        self.v = {i: torch.zeros_like(self.k[i]) for i in d.attn_layers}    # zeros, not empty: weight 0 * NaN garbage = NaN
        self.warm = False                # has one eager step run? (compiles and autotunes the Triton kernels)
        self.graph = self.logits = None


class FastBackbone:
    def __init__(self, weights, dims, slots):
        W, d = weights, dims             # our private dict: entries are popped so each bf16 tensor is freed once converted
        self.d, self.s = d, slots
        self.st = None

        def half(*names):
            return torch.cat([W.pop(n) for n in names]).to(FP16)

        def linear(*names):
            return Linear(half(*names))

        def full(name):
            return W.pop(name).float().contiguous()

        self.head = linear("embed_tokens.weight")                           # the LM head and the embedding table are one
        self.dev = self.head.W.device
        self.final_norm = full("norm.weight")
        self.layers = []
        for i, t in enumerate(d.layer_types):
            p = f"layers.{i}."
            L = dict(gdn=t == "linear_attention", in_norm=full(p + "input_layernorm.weight"),
                     post_norm=full(p + "post_attention_layernorm.weight"),
                     gate_up=linear(p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"),
                     down=linear(p + "mlp.down_proj.weight"))
            if L["gdn"]:
                q = p + "linear_attn."
                L.update(inp=linear(q + "in_proj_qkv.weight", q + "in_proj_z.weight", q + "in_proj_b.weight",
                                    q + "in_proj_a.weight"),
                         out=linear(q + "out_proj.weight"), conv_w=half(q + "conv1d.weight").squeeze(1).contiguous(),
                         A_log=full(q + "A_log"), dt_bias=full(q + "dt_bias"), norm_w=full(q + "norm.weight"))
            else:
                q = p + "self_attn."
                L.update(inp=linear(q + "q_proj.weight", q + "k_proj.weight", q + "v_proj.weight"),
                         out=linear(q + "o_proj.weight"),
                         q_norm=1.0 + full(q + "q_norm.weight"), k_norm=1.0 + full(q + "k_norm.weight"))
            self.layers.append(L)
        self.gdn_split = [d.conv_dim, d.lin_heads * d.lin_dv, d.lin_heads, d.lin_heads]
        self.inv_freq = 1.0 / (d.rope_theta ** (torch.arange(0, d.rotary_dim, 2, dtype=torch.float,
                                                             device=self.dev) / d.rotary_dim))

    # ------------------------------------------------------------ the model (shared by prefill and decode)
    def _forward(self, ids, st, rows, decode):
        """ids [b, T] = the sequences `rows` (a slice of the batch) -> logits [b, vocab] of the last position."""
        d = self.d
        T = ids.shape[1]
        h = F.embedding(ids, self.head.W).float()                            # the fp32 residual stream
        pos = st.pos if decode else torch.arange(T, device=self.dev)
        f = pos.float()[:, None] * self.inv_freq[None]
        f = torch.cat((f, f), dim=-1)
        cos, sin = f.cos(), f.sin()
        x = None                                                            # output of the previous block, not yet added
        for i, L in enumerate(self.layers):
            y = add_rmsnorm(h, x, L["in_norm"], d.eps)
            x = (self._gdn if L["gdn"] else self._attn)(i, L, y, st, rows, cos, sin, decode)
            y = add_rmsnorm(h, x, L["post_norm"], d.eps)
            x = L["down"](silu_mul(L["gate_up"](y)))
        if T > 1:
            h, x = h[:, -1:].contiguous(), x[:, -1:].contiguous()           # only the last position needs logits
        return self.head(add_rmsnorm(h, x, self.final_norm, d.eps)[:, 0])

    def _gdn(self, i, L, x, st, rows, cos, sin, decode):
        d, s = self.d, self.s
        B, T, _ = x.shape
        qkv, z, b, a = L["inp"](x).split(self.gdn_split, dim=-1)
        qkv, z, b, a = (t.contiguous() for t in (qkv, z, b, a))             # the kernels take contiguous tensors
        if decode:
            qkv = s.conv1d_decode(qkv[:, 0], st.conv[i], L["conv_w"])
            o = s.gdn_decode(qkv, a[:, 0], b[:, 0], L["A_log"], L["dt_bias"], st.ssm[i])
        else:
            qkv, conv = s.conv1d_prefill(qkv, L["conv_w"])
            o, ssm = s.gdn_prefill(qkv, a, b, L["A_log"], L["dt_bias"])
            st.conv[i][rows].copy_(conv)
            st.ssm[i][rows].copy_(ssm)
        y = s.gated_rmsnorm(o.reshape(-1, d.lin_dv), z.reshape(-1, d.lin_dv), L["norm_w"], d.eps)
        return L["out"](y.view(B, T, -1))

    def _attn(self, i, L, x, st, rows, cos, sin, decode):
        d = self.d
        B, T, _ = x.shape
        nh, kh, hd = d.n_heads, d.n_kv_heads, d.head_dim
        qg, k, v = L["inp"](x).split([2 * nh * hd, kh * hd, kh * hd], dim=-1)
        q, gate = qg.reshape(B, T, nh, 2 * hd).chunk(2, dim=-1)
        q = rope(norm32(q, L["q_norm"], d.eps).transpose(1, 2), cos, sin).to(FP16)                          # [B,nh,T,hd]
        k = rope(norm32(k.reshape(B, T, kh, hd), L["k_norm"], d.eps).transpose(1, 2), cos, sin).to(FP16)    # [B,kh,T,hd]
        v = v.reshape(B, T, kh, hd).transpose(1, 2)
        g = nh // kh                                                        # query heads that share one k/v head
        if decode:
            K, V = st.k[i], st.v[i]
            K.index_copy_(2, st.pos, k)                                     # write at the GPU-side position
            V.index_copy_(2, st.pos, v)
            # the whole cache takes part and unwritten places are masked: fixed shapes, as a graph needs
            s = torch.matmul(q.reshape(B, kh, g, hd) * hd ** -0.5, K.transpose(-1, -2)).float()             # [B,kh,g,cap]
            p = s.masked_fill(st.slots > st.pos, float("-inf")).softmax(-1).to(FP16)
            o = torch.matmul(p, V).reshape(B, nh, 1, hd)
        else:
            st.k[i][rows, :, :T] = k
            st.v[i][rows, :, :T] = v
            # repeat k/v per query head ourselves: with enable_gqa a T4 only has SDPA's slow "math" path
            k, v = (t[:, :, None].expand(B, kh, g, T, hd).reshape(B, nh, T, hd) for t in (k, v))
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=hd ** -0.5)
        o = o.transpose(1, 2) * torch.sigmoid(gate.float()).to(FP16)
        return L["out"](o.reshape(B, T, -1))

    # ------------------------------------------------------------ interface
    @torch.no_grad()
    def prefill(self, input_ids, max_len):
        B, T = input_ids.shape
        cap = triton.cdiv(max(max_len, T), CAP_STEP) * CAP_STEP
        if self.st is None or (self.st.B, self.st.cap) != (B, cap):
            self.st = None                                                  # free the old buffers (and graph) first
            self.st = DecodeState(B, cap, self.d, self.dev)
        st = self.st
        st.pos.fill_(T)
        n = max(1, PREFILL_TOKENS // T)                                     # sequences per slice
        out = [self._forward(input_ids[i:i + n], st, slice(i, min(i + n, B)), False) for i in range(0, B, n)]
        return out[0] if len(out) == 1 else torch.cat(out)

    @torch.no_grad()
    def decode(self, input_ids):
        st = self.st
        st.ids.copy_(input_ids)
        # A: first call -> run normally, because Triton's autotuner can't work while a graph is being recorded
        if not st.warm:
            st.warm = True
            return self._step(st)
        # B: second call -> record one decode step (this only writes the steps down, nothing runs yet)
        if st.graph is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                st.logits = self._step(st)
            st.graph = graph
        # C: every call from the second on -> play the recording (it reads the new token from st.ids)
        st.graph.replay()
        return st.logits.clone()                # a copy: the next replay writes into the same memory again

    def _step(self, st):
        logits = self._forward(st.ids[:, None], st, slice(None), True)
        st.pos.add_(1)
        return logits
