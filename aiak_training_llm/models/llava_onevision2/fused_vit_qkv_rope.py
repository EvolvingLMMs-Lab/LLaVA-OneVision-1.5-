"""Fused ViT QKV unpack + interleaved RoPE(Q, K) + contiguous V (OV_2_5_OPT_VIT_FUSED_QKV_ROPE=1).

Bitwise identical (N0) to SplitAlongDim(mixed_qkv) + fused_vision_rope(q) + fused_vision_rope(k) + v.contiguous():
- Forward replaces 2x _rope_fwd_kernel + SplitAlongDim + v.contiguous() (direct_copy_kernel_cuda)
  with 1 Triton kernel that loads cos/sin once per (row tile, head) and writes contiguous Q, K, V [N, H, 64].
- Backward replaces 2x _rope_bwd_kernel + SplitAlongDim backward cat (direct_copy_kernel_cuda)
  with 1 Triton kernel that reads (dQ, dK, dV) with arbitrary (s0, s1) strides and writes contiguous dMixedQKV.
"""
import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("OV_2_5_OPT_VIT_FUSED_QKV_ROPE") == "1"


@triton.jit
def _rne_bf16(x):
    """fp32 -> bf16 value (round-to-nearest-even) held in fp32; matches fused_vision_rope._rne_bf16."""
    b = x.to(tl.int32, bitcast=True)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & -65536
    return b.to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["n", "m_s0"])
def _qkv_rope_fwd_kernel(
    m_ptr, c_ptr, s_ptr, q_ptr, k_ptr, v_ptr,
    n, m_s0,
    H: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    h = tl.program_id(1)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    d = tl.arange(0, D)
    pd = d ^ 1
    rmask = rows < n
    m = rmask[:, None]
    r64 = rows.to(tl.int64)[:, None]
    h64 = h.to(tl.int64)

    c = tl.load(c_ptr + r64 * D + d[None, :], mask=m, other=0.0).to(tl.float32)
    s = tl.load(s_ptr + r64 * D + d[None, :], mask=m, other=0.0).to(tl.float32)
    is_even = (d % 2 == 0)[None, :]

    m_base = r64 * m_s0 + h64 * (3 * D)
    # Q
    q = tl.load(m_ptr + m_base + d[None, :], mask=m, other=0.0).to(tl.float32)
    qp = tl.load(m_ptr + m_base + pd[None, :], mask=m, other=0.0).to(tl.float32)
    neg_qp = (qp.to(tl.int32, bitcast=True) ^ -2147483648).to(tl.float32, bitcast=True)
    q_rot = tl.where(is_even, neg_qp, qp)
    q_out = _rne_bf16(_rne_bf16(q * c) + _rne_bf16(q_rot * s)).to(tl.bfloat16)

    # K
    k = tl.load(m_ptr + m_base + D + d[None, :], mask=m, other=0.0).to(tl.float32)
    kp = tl.load(m_ptr + m_base + D + pd[None, :], mask=m, other=0.0).to(tl.float32)
    neg_kp = (kp.to(tl.int32, bitcast=True) ^ -2147483648).to(tl.float32, bitcast=True)
    k_rot = tl.where(is_even, neg_kp, kp)
    k_out = _rne_bf16(_rne_bf16(k * c) + _rne_bf16(k_rot * s)).to(tl.bfloat16)

    # V (contiguous extract, no cast)
    v = tl.load(m_ptr + m_base + 2 * D + d[None, :], mask=m, other=0.0)

    o_base = (r64 * H + h64) * D + d[None, :]
    tl.store(q_ptr + o_base, q_out, mask=m)
    tl.store(k_ptr + o_base, k_out, mask=m)
    tl.store(v_ptr + o_base, v, mask=m)


@triton.jit(do_not_specialize=["n", "dq_s0", "dq_s1", "dk_s0", "dk_s1", "dv_s0", "dv_s1"])
def _qkv_rope_bwd_kernel(
    dq_ptr, dk_ptr, dv_ptr, c_ptr, s_ptr, dm_ptr,
    n, dq_s0, dq_s1, dk_s0, dk_s1, dv_s0, dv_s1,
    H: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    h = tl.program_id(1)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    d = tl.arange(0, D)
    pd = d ^ 1
    rmask = rows < n
    m = rmask[:, None]
    r64 = rows.to(tl.int64)[:, None]
    h64 = h.to(tl.int64)

    c = tl.load(c_ptr + r64 * D + d[None, :], mask=m, other=0.0).to(tl.float32)
    sp = tl.load(s_ptr + r64 * D + pd[None, :], mask=m, other=0.0).to(tl.float32)
    is_even = (d % 2 == 0)[None, :]

    # dQ
    dq_base = r64 * dq_s0 + h64 * dq_s1
    dq = tl.load(dq_ptr + dq_base + d[None, :], mask=m, other=0.0).to(tl.float32)
    dqp = tl.load(dq_ptr + dq_base + pd[None, :], mask=m, other=0.0).to(tl.float32)
    qa = _rne_bf16(dq * c)
    qb = _rne_bf16(dqp * sp)
    qb = tl.where(is_even, qb, (qb.to(tl.int32, bitcast=True) ^ -2147483648).to(tl.float32, bitcast=True))
    qob = _rne_bf16(qa + qb).to(tl.int32, bitcast=True)
    qob = tl.where(qob == -2147483648, 0, qob)
    dq_out = qob.to(tl.float32, bitcast=True).to(tl.bfloat16)

    # dK
    dk_base = r64 * dk_s0 + h64 * dk_s1
    dk = tl.load(dk_ptr + dk_base + d[None, :], mask=m, other=0.0).to(tl.float32)
    dkp = tl.load(dk_ptr + dk_base + pd[None, :], mask=m, other=0.0).to(tl.float32)
    ka = _rne_bf16(dk * c)
    kb = _rne_bf16(dkp * sp)
    kb = tl.where(is_even, kb, (kb.to(tl.int32, bitcast=True) ^ -2147483648).to(tl.float32, bitcast=True))
    kob = _rne_bf16(ka + kb).to(tl.int32, bitcast=True)
    kob = tl.where(kob == -2147483648, 0, kob)
    dk_out = kob.to(tl.float32, bitcast=True).to(tl.bfloat16)

    # dV
    dv_base = r64 * dv_s0 + h64 * dv_s1
    dv = tl.load(dv_ptr + dv_base + d[None, :], mask=m, other=0.0)

    dm_base = (r64 * H + h64) * (3 * D)
    tl.store(dm_ptr + dm_base + d[None, :], dq_out, mask=m)
    tl.store(dm_ptr + dm_base + D + d[None, :], dk_out, mask=m)
    tl.store(dm_ptr + dm_base + 2 * D + d[None, :], dv, mask=m)


_BLOCK_N = 32


class _FusedVitQkvRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mixed_qkv, cos_, sin_, H: int, D: int):
        # mixed_qkv: [N, 1, 3 * H * D] bf16
        N = mixed_qkv.shape[0]
        if mixed_qkv.stride(-1) != 1 or not mixed_qkv.is_contiguous():
            mixed_qkv = mixed_qkv.contiguous()
        q = torch.empty((N, H, D), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
        k = torch.empty((N, H, D), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
        v = torch.empty((N, H, D), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
        if N:
            _qkv_rope_fwd_kernel[(triton.cdiv(N, _BLOCK_N), H)](
                mixed_qkv, cos_, sin_, q, k, v,
                N, mixed_qkv.stride(0),
                H=H, D=D, BLOCK_N=_BLOCK_N, num_warps=4,
            )
        ctx.save_for_backward(cos_, sin_)
        ctx.H = H
        ctx.D = D
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        cos_, sin_ = ctx.saved_tensors
        H, D = ctx.H, ctx.D
        N = dq.shape[0]
        if dq.stride(2) != 1:
            dq = dq.contiguous()
        if dk.stride(2) != 1:
            dk = dk.contiguous()
        if dv.stride(2) != 1:
            dv = dv.contiguous()
        dm = torch.empty((N, 1, 3 * H * D), dtype=dq.dtype, device=dq.device)
        if N:
            _qkv_rope_bwd_kernel[(triton.cdiv(N, _BLOCK_N), H)](
                dq, dk, dv, cos_, sin_, dm,
                N, dq.stride(0), dq.stride(1),
                dk.stride(0), dk.stride(1),
                dv.stride(0), dv.stride(1),
                H=H, D=D, BLOCK_N=_BLOCK_N, num_warps=4,
            )
        return dm, None, None, None, None


def fused_vit_qkv_rope(mixed_qkv, cos_, sin_, H: int, D: int = 64):
    return _FusedVitQkvRopeFn.apply(mixed_qkv, cos_, sin_, H, D)
