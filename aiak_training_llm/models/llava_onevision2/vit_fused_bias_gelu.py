"""Fused exact Bias + GELU (erf) in Triton for ViT MLP (OV_2_5_OPT_VIT_FUSED_BIAS_GELU=1).

Replaces PyTorch's non-vectorized broadcast bias add + separate GELU forward/backward
launches with a single vectorized fused kernel (exact erf matching F.gelu(approximate='none')).
"""

import torch
import triton
import triton.language as tl

_INV_SQRT2 = tl.constexpr(0.7071067811865476)
_INV_SQRT2PI = tl.constexpr(0.3989422804014327)


@triton.jit(do_not_specialize=["N_ROWS"])
def _bias_gelu_fwd_kernel(
    X_ptr, B_ptr, Y_ptr, N_ROWS, D: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D
    b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r_start = pid_r * BLOCK_R
    r_end = tl.minimum(r_start + BLOCK_R, N_ROWS)
    for r in range(r_start, r_end):
        base = r.to(tl.int64) * D + offs
        x = tl.load(X_ptr + base, mask=mask, other=0.0).to(tl.float32)
        z = (x + b).to(tl.bfloat16).to(tl.float32)
        y = 0.5 * z * (1.0 + tl.math.erf(z * _INV_SQRT2))
        tl.store(Y_ptr + base, y.to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["N_ROWS"])
def _bias_gelu_bwd_kernel(
    dY_ptr, X_ptr, B_ptr, dX_ptr, dB_part_ptr,
    N_ROWS, D: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    b = tl.load(B_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    db_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    r_start = pid_r * BLOCK_R
    r_end = tl.minimum(r_start + BLOCK_R, N_ROWS)
    for r in range(r_start, r_end):
        base = r.to(tl.int64) * D + offs_d
        x = tl.load(X_ptr + base, mask=mask_d, other=0.0).to(tl.float32)
        dy = tl.load(dY_ptr + base, mask=mask_d, other=0.0).to(tl.float32)
        z = (x + b).to(tl.bfloat16).to(tl.float32)
        cdf = 0.5 * (1.0 + tl.math.erf(z * _INV_SQRT2))
        pdf = _INV_SQRT2PI * tl.exp(-0.5 * z * z)
        dz = dy * (cdf + z * pdf)
        tl.store(dX_ptr + base, dz.to(tl.bfloat16), mask=mask_d)
        db_acc += dz

    tl.store(dB_part_ptr + pid_r.to(tl.int64) * D + offs_d, db_acc, mask=mask_d)


class _FusedBiasGeluExactFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bias):
        x_c = x.contiguous()
        b_c = bias.contiguous()
        D = b_c.shape[0]
        N = x_c.numel() // D
        y = torch.empty_like(x_c)
        if N > 0:
            BLOCK_R = 16
            BLOCK_D = min(1024, triton.next_power_of_2(D))
            _bias_gelu_fwd_kernel[(triton.cdiv(N, BLOCK_R), triton.cdiv(D, BLOCK_D))](
                x_c, b_c, y, N, D=D, BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D, num_warps=4,
            )
        ctx.save_for_backward(x_c, b_c)
        return y

    @staticmethod
    def backward(ctx, dy):
        x_c, b_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        D = b_c.shape[0]
        N = x_c.numel() // D
        dx = torch.empty_like(x_c)
        if N == 0:
            return dx, torch.zeros_like(b_c)
        BLOCK_R = 64
        BLOCK_D = min(512, triton.next_power_of_2(D))
        n_rb = triton.cdiv(N, BLOCK_R)
        db_part = torch.empty((n_rb, D), dtype=torch.float32, device=x_c.device)
        _bias_gelu_bwd_kernel[(n_rb, triton.cdiv(D, BLOCK_D))](
            dy_c, x_c, b_c, dx, db_part,
            N, D=D, BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D, num_warps=4,
        )
        db = db_part.sum(dim=0).to(b_c.dtype)
        return dx, db


def fused_bias_gelu_exact(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    if (
        x.is_cuda
        and bias.is_cuda
        and x.dtype == torch.bfloat16
        and bias.dtype == torch.bfloat16
        and bias.ndim == 1
        and x.shape[-1] == bias.shape[0]
    ):
        return _FusedBiasGeluExactFn.apply(x, bias)
    return torch.nn.functional.gelu(x + bias)
