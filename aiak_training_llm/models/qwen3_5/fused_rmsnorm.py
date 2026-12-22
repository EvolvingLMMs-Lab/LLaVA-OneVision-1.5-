"""Zero-centered RMSNorm (Qwen3.5: y = x * rsqrt(mean(x^2) + eps) * (1 + w)) as one Triton kernel per direction.

Same math and rounding points as the eager Qwen3NextRMSNorm: statistics, normalization and the (1 + w) scale in
fp32, output cast to the input dtype; backward in fp32 with the weight gradient reduced in fp32 and returned in the
weight's dtype (as the eager graph's weight.float() backward does). Reduction order differs from the eager kernels
(equal up to rounding, not bitwise).
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['stride_x', 'stride_y'])
def _rms_fwd(X, W, Y, RSTD, stride_x, stride_y, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    y = (x * rstd) * (1.0 + w)
    tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty), mask=mask)
    tl.store(RSTD + row, rstd)


@triton.jit(do_not_specialize=['M', 'rows_per_prog'])
def _rms_bwd(DY, X, W, RSTD, DX, DWP, stride_dy, stride_x, stride_dx, M, N, rows_per_prog,
             BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    w1 = 1.0 + tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    dw = tl.zeros([BLOCK], dtype=tl.float32)
    start = pid * rows_per_prog
    end = tl.minimum(start + rows_per_prog, M)
    for row in range(start, end):
        x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + row)
        xhat = x * rstd
        g = dy * w1
        c = tl.sum(g * xhat, axis=0) / N
        dx = (g - xhat * c) * rstd
        tl.store(DX + row * stride_dx + cols, dx.to(DX.dtype.element_ty), mask=mask)
        dw += dy * xhat
    tl.store(DWP + pid * N + cols, dw, mask=mask)


def _rows(x):
    n = x.shape[-1]
    x2 = x.reshape(-1, n)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    return x2


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        shape = x.shape
        x2 = _rows(x)
        M, N = x2.shape
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        rstd = torch.empty((M,), dtype=torch.float32, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        if M > 0:
            _rms_fwd[(M,)](x2, weight, y, rstd, x2.stride(0), y.stride(0), N, eps, BLOCK=BLOCK,
                           num_warps=8 if BLOCK >= 2048 else 4)
        ctx.save_for_backward(x2, weight, rstd)
        ctx.shape = shape
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy):
        x2, weight, rstd = ctx.saved_tensors
        M, N = x2.shape
        dy2 = _rows(dy)
        dx = torch.empty_like(x2)
        BLOCK = triton.next_power_of_2(N)
        sms = torch.cuda.get_device_properties(x2.device).multi_processor_count
        nprog = max(1, min(M, sms * 4))
        rows_per_prog = (M + nprog - 1) // nprog
        nprog = (M + rows_per_prog - 1) // rows_per_prog if M > 0 else 1
        dwp = torch.zeros((nprog, N), dtype=torch.float32, device=x2.device)
        if M > 0:
            _rms_bwd[(nprog,)](dy2, x2, weight, rstd, dx, dwp, dy2.stride(0), x2.stride(0), dx.stride(0), M, N,
                               rows_per_prog, BLOCK=BLOCK, num_warps=8 if BLOCK >= 2048 else 4)
        dw = dwp.sum(0).to(weight.dtype)
        return dx.view(ctx.shape), dw, None


def fused_rmsnorm_zero_centered(x, weight, eps):
    return _FusedRMSNorm.apply(x, weight, eps)
