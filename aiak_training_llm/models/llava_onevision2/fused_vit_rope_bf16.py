"""Fused ViT rotary embedding (OV_2_5_OPT_FUSED_VIT_ROPE=1), bitwise identical to the eager formula.

apply_rotary_pos_emb_vision computes, for q and k of every ViT layer ([n, heads, head_dim] bf16, a strided view of
the qkv projection) and the cached bf16 tables cos_ / sin_ ([n, 1, head_dim]):

    out = (t * cos_) + (rotate_half(t) * sin_),   rotate_half: (x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...)

in eager PyTorch that is two strided negations, a stack copy, two broadcast multiplies and an add (six launches on
the non-vectorized TensorIterator path, ~20 bytes moved per element), plus as many again in backward. This module
does each direction in one pass with the same rounding points as eager bf16 arithmetic (every multiply and the add
rounded to bf16 from an fp32 result, round-to-nearest-even; the negation is exact):

    forward:  out[k] = bf16( bf16(t[k] * c[k]) + bf16(r[k] * s[k]) ),  r[2m] = -t[2m+1], r[2m+1] = t[2m]
    backward: dt[k]  = bf16( bf16(g[k] * c[k]) + sgn(k) * bf16(g[k^1] * s[k^1]) + 0 ),  sgn = +1 (k even), -1 (k odd)

The backward is what autograd computes for the eager graph: MulBackward gives g * cos_; the stack / neg / strided
slice backward scatters +-bf16(g * sin_) of the partner element into zero-initialised gradients, and the three
contributions are summed in bf16 (adding the +0 of the zero fill turns a -0 sum into +0, hence the `+ 0`).
No atomics: deterministic. Shapes / dtypes outside the guarded case fall back to the eager formula.
"""
import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("OV_2_5_OPT_FUSED_VIT_ROPE") == "1"


@triton.jit
def _rne_bf16(x):
    """fp32 -> the bf16 value (round to nearest even) held in fp32, by integer arithmetic on the bits (c10's
    round_to_nearest_even for finite values). Integer ops keep the compiler from contracting the rounded product
    into an FMA with the following add, which a float round trip (.to(bf16).to(fp32)) did not prevent."""
    b = x.to(tl.int32, bitcast=True)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & -65536
    return b.to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["n", "t_s0", "t_s1", "o_s0", "o_s1"])
def _rope_fwd_kernel(t_ptr, c_ptr, s_ptr, o_ptr, n, t_s0, t_s1, o_s0, o_s1,
                     H: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)                       # tokens
    hd = tl.arange(0, H * D)                                           # (head, dim) flattened
    h = hd // D
    d = hd % D
    pd = d ^ 1                                                         # partner dim
    rmask = rows < n
    m = rmask[:, None]
    r64 = rows.to(tl.int64)[:, None]
    t = tl.load(t_ptr + r64 * t_s0 + (h * t_s1 + d)[None, :], mask=m, other=0.0).to(tl.float32)
    tp = tl.load(t_ptr + r64 * t_s0 + (h * t_s1 + pd)[None, :], mask=m, other=0.0).to(tl.float32)
    c = tl.load(c_ptr + r64 * D + d[None, :], mask=m, other=0.0).to(tl.float32)
    s = tl.load(s_ptr + r64 * D + d[None, :], mask=m, other=0.0).to(tl.float32)
    neg_tp = (tp.to(tl.int32, bitcast=True) ^ -2147483648).to(tl.float32, bitcast=True)   # exact -x, also for 0
    rot = tl.where((d % 2 == 0)[None, :], neg_tp, tp)
    a = _rne_bf16(t * c)
    b = _rne_bf16(rot * s)
    out = _rne_bf16(a + b).to(tl.bfloat16)                             # exact: already a bf16 value
    tl.store(o_ptr + r64 * o_s0 + (h * o_s1 + d)[None, :], out, mask=m)


@triton.jit(do_not_specialize=["n", "g_s0", "g_s1"])
def _rope_bwd_kernel(g_ptr, c_ptr, s_ptr, o_ptr, n, g_s0, g_s1,
                     H: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    hd = tl.arange(0, H * D)
    h = hd // D
    d = hd % D
    pd = d ^ 1
    rmask = rows < n
    m = rmask[:, None]
    r64 = rows.to(tl.int64)[:, None]
    g = tl.load(g_ptr + r64 * g_s0 + (h * g_s1 + d)[None, :], mask=m, other=0.0).to(tl.float32)
    gp = tl.load(g_ptr + r64 * g_s0 + (h * g_s1 + pd)[None, :], mask=m, other=0.0).to(tl.float32)
    c = tl.load(c_ptr + r64 * D + d[None, :], mask=m, other=0.0).to(tl.float32)
    sp = tl.load(s_ptr + r64 * D + pd[None, :], mask=m, other=0.0).to(tl.float32)
    a = _rne_bf16(g * c)
    b = _rne_bf16(gp * sp)
    b = tl.where((d % 2 == 0)[None, :], b, (b.to(tl.int32, bitcast=True) ^ -2147483648).to(tl.float32, bitcast=True))
    ob = _rne_bf16(a + b).to(tl.int32, bitcast=True)
    ob = tl.where(ob == -2147483648, 0, ob)                            # -0 -> +0 (the zero-filled slice grads)
    out = ob.to(tl.float32, bitcast=True).to(tl.bfloat16)
    tl.store(o_ptr + r64 * (H * D) + hd[None, :], out, mask=m)


_BLOCK_N = 8


class _FusedVisionRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t, cos_, sin_):
        n, H, D = t.shape
        out = torch.empty((n, H, D), dtype=t.dtype, device=t.device)
        grid = (triton.cdiv(n, _BLOCK_N),)
        if n:
            _rope_fwd_kernel[grid](t, cos_, sin_, out, n, t.stride(0), t.stride(1), out.stride(0), out.stride(1),
                                   H=H, D=D, BLOCK_N=_BLOCK_N)
        ctx.save_for_backward(cos_, sin_)
        return out

    @staticmethod
    def backward(ctx, g):
        cos_, sin_ = ctx.saved_tensors
        n, H, D = g.shape
        if g.stride(2) != 1:
            g = g.contiguous()
        dt = torch.empty((n, H, D), dtype=g.dtype, device=g.device)
        grid = (triton.cdiv(n, _BLOCK_N),)
        if n:
            _rope_bwd_kernel[grid](g, cos_, sin_, dt, n, g.stride(0), g.stride(1), H=H, D=D, BLOCK_N=_BLOCK_N)
        return dt, None, None


def usable(t, cos_, sin_):
    """The guarded case: [n, H, D] bf16 with a contiguous last dim, tables [n, 1, D] contiguous bf16, H * D a power
    of two (one program covers a token's heads), D even."""
    if t.dim() != 3 or t.dtype != torch.bfloat16 or not t.is_cuda or t.stride(2) != 1:
        return False
    n, H, D = t.shape
    if D % 2 or (H * D) & (H * D - 1) or H * D > 4096:
        return False
    for x in (cos_, sin_):
        if x.dtype != torch.bfloat16 or tuple(x.shape) != (n, 1, D) or not x.is_contiguous():
            return False
    return True


def fused_vision_rope(t, cos_, sin_):
    return _FusedVisionRope.apply(t, cos_, sin_)
