"""Blackwell (sm100) TMA Triton causal varlen GQA FlashAttention for head_dim=256.

Opt-in via OV_2_5_OPT_LM_TRITON_ATTN=1.

Motivation:
  On B200 (sm100), neither cuDNN 9.20 nor CUTLASS sm100 FMHA supports causal varlen
  head_dim=256 attention, so the 10 LM full-attention layers fall back to flash-attn 2
  (sm80 kernels, ~4 % of B200 peak, ~1.82 s/it on the 8-rank critical path).
  This module provides a TMA-accelerated Triton 3.7 kernel (tcgen05 MMA) for THD
  varlen causal bf16 GQA with D=256:
    - Forward:  BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=2 (~1.92x FA2)
    - Backward: deterministic 2-kernel split (zero atomics, works identically in
      deterministic and non-deterministic modes):
        * dKdV: BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=1, split over
                all H_Q query heads with fp32 reduction across each GQA group
        * dQ:   BLOCK_M=128, BLOCK_N=32, num_warps=8, num_stages=2
    - Zero host synchronization (tile schedule built on GPU from cu_seqlens).
"""

import math
import os

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

_RCP_LN2 = 1.4426950408889634


@triton.jit
def _build_tile_table_kernel(
    CuSeqlens,
    TileStart,
    TileEnd,
    TileLocal,
    num_seqs,
    max_tiles,
    BLOCK: tl.constexpr,
    REVERSE_LOCAL: tl.constexpr,
):
    tid = 0
    for b in range(num_seqs):
        s0 = tl.load(CuSeqlens + b)
        s1 = tl.load(CuSeqlens + b + 1)
        slen = s1 - s0
        if slen > 0:
            nt = (slen + BLOCK - 1) // BLOCK
            for t in range(nt):
                loc = (nt - 1 - t) * BLOCK if REVERSE_LOCAL else t * BLOCK
                tl.store(TileStart + tid, s0)
                tl.store(TileEnd + tid, s1)
                tl.store(TileLocal + tid, loc)
                tid += 1
    while tid < max_tiles:
        tl.store(TileStart + tid, 0)
        tl.store(TileEnd + tid, -1)
        tl.store(TileLocal + tid, 0)
        tid += 1


@triton.jit
def _fwd_tma_varlen_kernel(
    Q_desc, K_desc, V_desc, O_ptr, Lse_ptr,
    TileStart, TileEnd, TileLocal,
    H_Q, sm_scale_log2,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGES: tl.constexpr,
):
    pid_t = tl.program_id(0)
    hq = tl.program_id(1)
    hkv = hq // G

    seq_end = tl.load(TileEnd + pid_t)
    if seq_end < 0:
        return
    seq_start = tl.load(TileStart + pid_t)
    local_m = tl.load(TileLocal + pid_t)
    seq_len = seq_end - seq_start

    m_start = seq_start + local_m
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, 256)
    mask_m = offs_m < seq_end

    q = Q_desc.load([m_start, hq, 0]).reshape(BLOCK_M, 256)

    acc = tl.zeros([BLOCK_M, 256], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    full_end = (local_m // BLOCK_N) * BLOCK_N
    for k_loc in tl.range(0, full_end, BLOCK_N, num_stages=STAGES):
        k_start = seq_start + k_loc
        k = K_desc.load([k_start, hkv, 0]).reshape(BLOCK_N, 256)
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = V_desc.load([k_start, hkv, 0]).reshape(BLOCK_N, 256)
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij

    end_loc = tl.minimum(local_m + BLOCK_M, seq_len)
    for k_loc in tl.range(full_end, end_loc, BLOCK_N, num_stages=1):
        k_start = seq_start + k_loc
        k_pos = k_start + offs_n
        k = K_desc.load([k_start, hkv, 0]).reshape(BLOCK_N, 256)
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        causal = (offs_m[:, None] >= k_pos[None, :]) & (k_pos[None, :] < seq_end)
        qk = tl.where(causal, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        m_ij = tl.where(mask_m, m_ij, 0.0)
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(causal, p, 0.0)
        alpha = tl.math.exp2(m_i - m_ij)
        alpha = tl.where(mask_m, alpha, 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = V_desc.load([k_start, hkv, 0]).reshape(BLOCK_N, 256)
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij

    inv_l = tl.where(mask_m, 1.0 / l_i, 0.0)
    lse = m_i + tl.math.log2(tl.where(mask_m, l_i, 1.0))
    out = (acc * inv_l[:, None]).to(tl.bfloat16)

    row_off = offs_m.to(tl.int64) * H_Q + hq
    tl.store(O_ptr + row_off[:, None] * 256 + offs_d[None, :], out, mask=mask_m[:, None])
    tl.store(Lse_ptr + row_off, lse, mask=mask_m)


@triton.jit
def _bwd_delta_kernel(O_ptr, dO_ptr, Delta_ptr, N_ROWS, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    offs_r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_d = tl.arange(0, 256)
    mask_r = offs_r < N_ROWS
    ptrs = offs_r.to(tl.int64)[:, None] * 256 + offs_d[None, :]
    o = tl.load(O_ptr + ptrs, mask=mask_r[:, None], other=0.0).to(tl.float32)
    do = tl.load(dO_ptr + ptrs, mask=mask_r[:, None], other=0.0).to(tl.float32)
    tl.store(Delta_ptr + offs_r, tl.sum(o * do, 1), mask=mask_r)


@triton.jit
def _bwd_dkdv_tma_varlen_kernel(
    Q_desc, K_desc, V_desc, dO_desc, Lse_ptr, Delta_ptr,
    dK_part_ptr, dV_part_ptr,
    TileStart, TileEnd, TileLocal,
    T, H_Q, H_KV, sm_scale, sm_scale_log2,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_t = tl.program_id(0)
    hq = tl.program_id(1)
    hkv = hq // G
    g_idx = hq % G

    seq_end = tl.load(TileEnd + pid_t)
    if seq_end < 0:
        return
    seq_start = tl.load(TileStart + pid_t)
    local_n = tl.load(TileLocal + pid_t)
    seq_len = seq_end - seq_start

    n_start = seq_start + local_n
    offs_n = n_start + tl.arange(0, BLOCK_N)
    offs_m_base = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, 256)
    mask_n = offs_n < seq_end

    k = K_desc.load([n_start, hkv, 0]).reshape(BLOCK_N, 256)
    v = V_desc.load([n_start, hkv, 0]).reshape(BLOCK_N, 256)
    dk = tl.zeros([BLOCK_N, 256], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, 256], dtype=tl.float32)

    q_loc_begin = (local_n // BLOCK_M) * BLOCK_M
    for q_loc in tl.range(q_loc_begin, seq_len, BLOCK_M, num_stages=1):
        q_start = seq_start + q_loc
        q_pos = q_start + offs_m_base
        mask_q = q_pos < seq_end
        q_off = q_pos.to(tl.int64) * H_Q + hq
        lse = tl.load(Lse_ptr + q_off, mask=mask_q, other=0.0)
        delta = tl.load(Delta_ptr + q_off, mask=mask_q, other=0.0)

        q = Q_desc.load([q_start, hq, 0]).reshape(BLOCK_M, 256)
        do = dO_desc.load([q_start, hq, 0]).reshape(BLOCK_M, 256)

        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        p = tl.math.exp2(qk - lse[:, None])
        if q_loc < local_n + BLOCK_N:
            causal = (q_pos[:, None] >= offs_n[None, :]) & mask_q[:, None] & mask_n[None, :]
            p = tl.where(causal, p, 0.0)
        else:
            p = tl.where(mask_q[:, None] & mask_n[None, :], p, 0.0)

        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - delta[:, None])).to(tl.bfloat16)
        dk = tl.dot(tl.trans(ds), q, dk)

    base_out = (g_idx.to(tl.int64) * T + offs_n.to(tl.int64)) * H_KV + hkv
    out_ptrs = base_out[:, None] * 256 + offs_d[None, :]
    tl.store(dK_part_ptr + out_ptrs, dk * sm_scale, mask=mask_n[:, None])
    tl.store(dV_part_ptr + out_ptrs, dv, mask=mask_n[:, None])



@triton.jit
def _bwd_dkdv_tma_varlen_split_kernel(
    Q_desc, K_desc, V_desc, dO_desc, Lse_ptr, Delta_ptr,
    dK_part_ptr, dV_part_ptr,
    TileStart, TileEnd, TileLocal,
    T, H_Q, H_KV, sm_scale, sm_scale_log2,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_t = tl.program_id(0)
    hq = tl.program_id(1)
    hkv = hq // G
    g_idx = hq % G

    seq_end = tl.load(TileEnd + pid_t)
    if seq_end < 0:
        return
    seq_start = tl.load(TileStart + pid_t)
    local_n = tl.load(TileLocal + pid_t)
    seq_len = seq_end - seq_start

    n_start = seq_start + local_n
    offs_n = n_start + tl.arange(0, BLOCK_N)
    offs_m_base = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, 256)
    mask_n = offs_n < seq_end

    k = K_desc.load([n_start, hkv, 0]).reshape(BLOCK_N, 256)
    v = V_desc.load([n_start, hkv, 0]).reshape(BLOCK_N, 256)
    dk = tl.zeros([BLOCK_N, 256], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, 256], dtype=tl.float32)

    q_loc_begin = (local_n // BLOCK_M) * BLOCK_M
    diag_end = tl.minimum(((local_n + BLOCK_N + BLOCK_M - 1) // BLOCK_M) * BLOCK_M, seq_len)
    full_end = (seq_len // BLOCK_M) * BLOCK_M
    if full_end < diag_end:
        full_end = diag_end

    # 1) Diagonal tiles overlapping [local_n, local_n + BLOCK_N)
    for q_loc in tl.range(q_loc_begin, diag_end, BLOCK_M, num_stages=1):
        q_start = seq_start + q_loc
        q_pos = q_start + offs_m_base
        mask_q = q_pos < seq_end
        q_off = q_pos.to(tl.int64) * H_Q + hq
        lse = tl.load(Lse_ptr + q_off, mask=mask_q, other=0.0)
        delta = tl.load(Delta_ptr + q_off, mask=mask_q, other=0.0)
        q = Q_desc.load([q_start, hq, 0]).reshape(BLOCK_M, 256)
        do = dO_desc.load([q_start, hq, 0]).reshape(BLOCK_M, 256)
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        p = tl.math.exp2(qk - lse[:, None])
        causal = (q_pos[:, None] >= offs_n[None, :]) & mask_q[:, None] & mask_n[None, :]
        p = tl.where(causal, p, 0.0)
        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - delta[:, None])).to(tl.bfloat16)
        dk = tl.dot(tl.trans(ds), q, dk)

    # 2) Full interior tiles: strictly below diagonal and inside seq_len (branchless, no mask)
    for q_loc in tl.range(diag_end, full_end, BLOCK_M, num_stages=1):
        q_start = seq_start + q_loc
        q_pos = q_start + offs_m_base
        q_off = q_pos.to(tl.int64) * H_Q + hq
        lse = tl.load(Lse_ptr + q_off)
        delta = tl.load(Delta_ptr + q_off)
        q = Q_desc.load([q_start, hq, 0]).reshape(BLOCK_M, 256)
        do = dO_desc.load([q_start, hq, 0]).reshape(BLOCK_M, 256)
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        p = tl.math.exp2(qk - lse[:, None])
        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - delta[:, None])).to(tl.bfloat16)
        dk = tl.dot(tl.trans(ds), q, dk)

    # 3) Tail partial tile (seq_len not divisible by BLOCK_M)
    for q_loc in tl.range(full_end, seq_len, BLOCK_M, num_stages=1):
        q_start = seq_start + q_loc
        q_pos = q_start + offs_m_base
        mask_q = q_pos < seq_end
        q_off = q_pos.to(tl.int64) * H_Q + hq
        lse = tl.load(Lse_ptr + q_off, mask=mask_q, other=0.0)
        delta = tl.load(Delta_ptr + q_off, mask=mask_q, other=0.0)
        q = Q_desc.load([q_start, hq, 0]).reshape(BLOCK_M, 256)
        do = dO_desc.load([q_start, hq, 0]).reshape(BLOCK_M, 256)
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        p = tl.math.exp2(qk - lse[:, None])
        p = tl.where(mask_q[:, None] & mask_n[None, :], p, 0.0)
        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - delta[:, None])).to(tl.bfloat16)
        dk = tl.dot(tl.trans(ds), q, dk)

    base_out = (g_idx.to(tl.int64) * T + offs_n.to(tl.int64)) * H_KV + hkv
    out_ptrs = base_out[:, None] * 256 + offs_d[None, :]
    tl.store(dK_part_ptr + out_ptrs, dk * sm_scale, mask=mask_n[:, None])
    tl.store(dV_part_ptr + out_ptrs, dv, mask=mask_n[:, None])


@triton.jit
def _bwd_dq_tma_varlen_kernel(
    Q_desc, K_desc, V_desc, dO_desc, Lse_ptr, Delta_ptr, dQ_ptr,
    TileStart, TileEnd, TileLocal,
    H_Q, sm_scale, sm_scale_log2,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGES: tl.constexpr,
):
    pid_t = tl.program_id(0)
    hq = tl.program_id(1)
    hkv = hq // G

    seq_end = tl.load(TileEnd + pid_t)
    if seq_end < 0:
        return
    seq_start = tl.load(TileStart + pid_t)
    local_m = tl.load(TileLocal + pid_t)
    seq_len = seq_end - seq_start

    m_start = seq_start + local_m
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, 256)
    mask_m = offs_m < seq_end

    q_off = offs_m.to(tl.int64) * H_Q + hq
    lse = tl.load(Lse_ptr + q_off, mask=mask_m, other=0.0)
    delta = tl.load(Delta_ptr + q_off, mask=mask_m, other=0.0)

    q = Q_desc.load([m_start, hq, 0]).reshape(BLOCK_M, 256)
    do = dO_desc.load([m_start, hq, 0]).reshape(BLOCK_M, 256)
    dq = tl.zeros([BLOCK_M, 256], dtype=tl.float32)

    full_end = (local_m // BLOCK_N) * BLOCK_N
    for k_loc in tl.range(0, full_end, BLOCK_N, num_stages=STAGES):
        k_start = seq_start + k_loc
        k = K_desc.load([k_start, hkv, 0]).reshape(BLOCK_N, 256)
        v = V_desc.load([k_start, hkv, 0]).reshape(BLOCK_N, 256)
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        p = tl.math.exp2(qk - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - delta[:, None])).to(tl.bfloat16)
        dq = tl.dot(ds, k, dq)

    end_loc = tl.minimum(local_m + BLOCK_M, seq_len)
    for k_loc in tl.range(full_end, end_loc, BLOCK_N, num_stages=1):
        k_start = seq_start + k_loc
        k_pos = k_start + offs_n
        k = K_desc.load([k_start, hkv, 0]).reshape(BLOCK_N, 256)
        v = V_desc.load([k_start, hkv, 0]).reshape(BLOCK_N, 256)
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        p = tl.math.exp2(qk - lse[:, None])
        causal = (offs_m[:, None] >= k_pos[None, :]) & mask_m[:, None] & (k_pos[None, :] < seq_end)
        p = tl.where(causal, p, 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - delta[:, None])).to(tl.bfloat16)
        dq = tl.dot(ds, k, dq)

    tl.store(dQ_ptr + q_off[:, None] * 256 + offs_d[None, :], (dq * sm_scale).to(tl.bfloat16), mask=mask_m[:, None])


def _build_tiles(cu_seqlens: torch.Tensor, T: int, block: int, reverse_local: bool):
    num_seqs = int(cu_seqlens.shape[0]) - 1
    max_tiles = (T // block) + num_seqs
    if max_tiles == 0:
        empty = torch.empty((0,), device=cu_seqlens.device, dtype=torch.int32)
        return empty, empty, empty, 0
    t_start = torch.empty((max_tiles,), device=cu_seqlens.device, dtype=torch.int32)
    t_end = torch.empty((max_tiles,), device=cu_seqlens.device, dtype=torch.int32)
    t_local = torch.empty((max_tiles,), device=cu_seqlens.device, dtype=torch.int32)
    _build_tile_table_kernel[(1,)](
        cu_seqlens, t_start, t_end, t_local,
        num_seqs, max_tiles,
        BLOCK=block, REVERSE_LOCAL=reverse_local,
        num_warps=1,
    )
    return t_start, t_end, t_local, max_tiles


class _LmTritonD256AttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, softmax_scale):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        cu = cu_seqlens.to(dtype=torch.int32).contiguous()

        T, Hq, D = q.shape
        Hkv = k.shape[1]
        G = Hq // Hkv
        assert D == 256 and q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16

        o = torch.zeros_like(q)
        lse = torch.empty((T, Hq), device=q.device, dtype=torch.float32)
        if T == 0:
            ctx.save_for_backward(q, k, v, o, lse, cu)
            ctx.softmax_scale = softmax_scale
            return o

        BM, BN = 128, 64
        t_start, t_end, t_local, max_tiles = _build_tiles(cu, T, BM, reverse_local=True)

        Qd = TensorDescriptor.from_tensor(q, [BM, 1, 256])
        Kd = TensorDescriptor.from_tensor(k, [BN, 1, 256])
        Vd = TensorDescriptor.from_tensor(v, [BN, 1, 256])

        _fwd_tma_varlen_kernel[(max_tiles, Hq)](
            Qd, Kd, Vd, o, lse,
            t_start, t_end, t_local,
            Hq, float(softmax_scale) * _RCP_LN2,
            G=G, BLOCK_M=BM, BLOCK_N=BN, STAGES=2,
            num_warps=8,
        )
        ctx.save_for_backward(q, k, v, o, lse, cu)
        ctx.softmax_scale = softmax_scale
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, cu = ctx.saved_tensors
        dq, dk, dv = _bwd_tma_varlen_raw(q, k, v, o, lse, cu, do, float(ctx.softmax_scale))
        return dq, dk, dv, None, None


def _bwd_tma_varlen_raw(q, k, v, o, lse, cu, do, softmax_scale: float, kv_fp32: bool = False):
    do = do.contiguous()
    T, Hq, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    if T == 0:
        kv_dt = torch.float32 if kv_fp32 else k.dtype
        return torch.empty_like(q), torch.empty(k.shape, device=k.device, dtype=kv_dt), torch.empty(v.shape, device=v.device, dtype=kv_dt)

    delta = torch.empty((T, Hq), device=q.device, dtype=torch.float32)
    n_rows = T * Hq
    _bwd_delta_kernel[(triton.cdiv(n_rows, 32),)](
        o, do, delta, n_rows, BLOCK_R=32, num_warps=4,
    )

    # 1) dKdV: BM=128, BN=64, split over all H_Q heads for full SM utilization + determinism
    BM_KV, BN_KV = 128, 64
    kv_start, kv_end, kv_local, kv_tiles = _build_tiles(cu, T, BN_KV, reverse_local=False)
    Qd_kv = TensorDescriptor.from_tensor(q, [BM_KV, 1, 256])
    Kd_kv = TensorDescriptor.from_tensor(k, [BN_KV, 1, 256])
    Vd_kv = TensorDescriptor.from_tensor(v, [BN_KV, 1, 256])
    dOd_kv = TensorDescriptor.from_tensor(do, [BM_KV, 1, 256])

    dk_part = torch.zeros((G, T, Hkv, 256), device=q.device, dtype=torch.float32)
    dv_part = torch.zeros((G, T, Hkv, 256), device=q.device, dtype=torch.float32)
    _dkdv_k = (
        _bwd_dkdv_tma_varlen_split_kernel
        if os.environ.get("OV_2_5_OPT_LM_ATTN_DKDV_SPLIT") == "1"
        else _bwd_dkdv_tma_varlen_kernel
    )
    _dkdv_k[(kv_tiles, Hq)](
        Qd_kv, Kd_kv, Vd_kv, dOd_kv, lse, delta,
        dk_part, dv_part,
        kv_start, kv_end, kv_local,
        T, Hq, Hkv, softmax_scale, softmax_scale * _RCP_LN2,
        G=G, BLOCK_M=BM_KV, BLOCK_N=BN_KV,
        num_warps=8,
    )
    dk = dk_part.sum(dim=0)
    dv = dv_part.sum(dim=0)
    if not kv_fp32:
        dk = dk.to(torch.bfloat16)
        dv = dv.to(torch.bfloat16)
    del dk_part, dv_part

    # 2) dQ: BM=128, BN=32, STAGES=2
    BM_Q, BN_Q = 128, 32
    q_start, q_end, q_local, q_tiles = _build_tiles(cu, T, BM_Q, reverse_local=True)
    Qd_q = TensorDescriptor.from_tensor(q, [BM_Q, 1, 256])
    Kd_q = TensorDescriptor.from_tensor(k, [BN_Q, 1, 256])
    Vd_q = TensorDescriptor.from_tensor(v, [BN_Q, 1, 256])
    dOd_q = TensorDescriptor.from_tensor(do, [BM_Q, 1, 256])

    dq = torch.zeros_like(q)
    _bwd_dq_tma_varlen_kernel[(q_tiles, Hq)](
        Qd_q, Kd_q, Vd_q, dOd_q, lse, delta, dq,
        q_start, q_end, q_local,
        Hq, softmax_scale, softmax_scale * _RCP_LN2,
        G=G, BLOCK_M=BM_Q, BLOCK_N=BN_Q, STAGES=2,
        num_warps=8,
    )
    return dq, dk, dv


def _fwd_tma_varlen_raw(q, k, v, cu_seqlens, softmax_scale):
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    cu = cu_seqlens.to(dtype=torch.int32).contiguous()
    T, Hq, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    o = torch.zeros_like(q)
    lse = torch.empty((T, Hq), device=q.device, dtype=torch.float32)
    if T == 0:
        return o, lse, cu
    BM, BN = 128, 64
    t_start, t_end, t_local, max_tiles = _build_tiles(cu, T, BM, reverse_local=True)
    Qd = TensorDescriptor.from_tensor(q, [BM, 1, 256])
    Kd = TensorDescriptor.from_tensor(k, [BN, 1, 256])
    Vd = TensorDescriptor.from_tensor(v, [BN, 1, 256])
    _fwd_tma_varlen_kernel[(max_tiles, Hq)](
        Qd, Kd, Vd, o, lse,
        t_start, t_end, t_local,
        Hq, float(softmax_scale) * _RCP_LN2,
        G=G, BLOCK_M=BM, BLOCK_N=BN, STAGES=2,
        num_warps=8,
    )
    return o, lse, cu


class _LmTritonD256AttnCachedFn(torch.autograd.Function):
    """Autograd wrapper that reuses precomputed (o, lse) from checkpoint forward (bitwise identical)."""
    @staticmethod
    def forward(ctx, q, k, v, cu, o, lse, softmax_scale):
        ctx.save_for_backward(q.contiguous(), k.contiguous(), v.contiguous(), o, lse, cu)
        ctx.softmax_scale = softmax_scale
        return o.view_as(o)

    @staticmethod
    def backward(ctx, do):
        dq, dk, dv, _, _ = _LmTritonD256AttnFn.backward(ctx, do)
        return dq, dk, dv, None, None, None, None


def lm_triton_d256_attn_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(q.shape[-1])
    return _LmTritonD256AttnFn.apply(q, k, v, cu_seqlens, softmax_scale)


_LM_TRITON_CLS = None


def make_lm_triton_d256_attention_class():
    """Return a TEDotProductAttention subclass routing causal THD d=256 to Triton TMA."""
    global _LM_TRITON_CLS
    if _LM_TRITON_CLS is not None:
        return _LM_TRITON_CLS

    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from megatron.core.transformer.enums import AttnMaskType

    class LmTritonD256TEDotProductAttention(TEDotProductAttention):
        def forward(
            self,
            query,
            key,
            value,
            attention_mask,
            attn_mask_type=None,
            attention_bias=None,
            packed_seq_params=None,
        ):
            if (
                packed_seq_params is not None
                and packed_seq_params.qkv_format == "thd"
                and packed_seq_params.cu_seqlens_q is not None
                and packed_seq_params.cu_seqlens_q_padded is None
                and packed_seq_params.cu_seqlens_kv_padded is None
                and (packed_seq_params.cu_seqlens_kv is None
                     or packed_seq_params.cu_seqlens_kv is packed_seq_params.cu_seqlens_q
                     or packed_seq_params.cu_seqlens_kv.data_ptr() == packed_seq_params.cu_seqlens_q.data_ptr())
                and attention_bias is None
                and (attn_mask_type is None
                     or attn_mask_type == AttnMaskType.causal
                     or attn_mask_type == AttnMaskType.padding_causal)
                and self.config.window_size is None
                and self.config.context_parallel_size == 1
                and not self.config.apply_query_key_layer_scaling
                and self.config.position_embedding_type != "alibi"
                and query.is_cuda
                and query.ndim == 3
                and query.shape[-1] == 256
                and query.dtype == torch.bfloat16
                and key.dtype == torch.bfloat16
                and value.dtype == torch.bfloat16
                and getattr(self, "attention_dropout", 0.0) == 0.0
                and query.shape[1] % key.shape[1] == 0
            ):
                scale = getattr(self, "softmax_scale", None)
                if scale is None:
                    scale = 1.0 / math.sqrt(256)
                if (
                    os.environ.get("OV_2_5_OPT_LM_ATTN_DP_BALANCE") == "1"
                    and query.shape[1] == 16
                    and key.shape[1] == 2
                ):
                    from aiak_training_llm.models.qwen3_5.lm_attn_balance import (
                        get_lm_attn_balance_plan,
                        balanced_lm_attn_fwd_raw,
                        _BalancedLmAttnCachedFn,
                        _BalancedLmAttnFn,
                    )
                    plan = get_lm_attn_balance_plan(packed_seq_params, query.shape[0], query.device)
                    if plan is not None:
                        if os.environ.get("OV_2_5_OPT_CACHE_LM_ATTN_FWD") == "1" and self.training:
                            if not torch.is_grad_enabled():
                                o_loc, o_r, lse_r, cu_r = balanced_lm_attn_fwd_raw(query, key, value, plan, scale)
                                self._cached_lm_attn_bal = (o_r.detach(), lse_r.detach(), cu_r, plan)
                                return o_loc.reshape(o_loc.shape[0], -1)
                            cached_b = getattr(self, "_cached_lm_attn_bal", None)
                            if cached_b is not None:
                                self._cached_lm_attn_bal = None
                                o_r, lse_r, cu_r, plan_c = cached_b
                                if plan_c.T_local == query.shape[0]:
                                    out = _BalancedLmAttnCachedFn.apply(
                                        query, key, value, o_r.detach(), lse_r.detach(), cu_r, plan_c, scale,
                                    )
                                    return out.reshape(out.shape[0], -1)
                        out = _BalancedLmAttnFn.apply(query, key, value, plan, scale)
                        return out.reshape(out.shape[0], -1)
                if os.environ.get("OV_2_5_OPT_CACHE_LM_ATTN_FWD") == "1" and self.training:
                    if not torch.is_grad_enabled():
                        # Forward pass inside activation checkpoint: compute and stash (o, lse).
                        o, lse, cu = _fwd_tma_varlen_raw(query, key, value, packed_seq_params.cu_seqlens_q, scale)
                        self._cached_lm_attn_fwd = (o.detach(), lse.detach(), cu)
                        return o.reshape(o.shape[0], -1)
                    cached = getattr(self, "_cached_lm_attn_fwd", None)
                    if cached is not None:
                        self._cached_lm_attn_fwd = None
                        o_c, lse_c, cu_c = cached
                        if o_c.shape == query.shape and o_c.device == query.device:
                            out = _LmTritonD256AttnCachedFn.apply(
                                query, key, value, cu_c, o_c.detach(), lse_c.detach(), scale,
                            )
                            return out.reshape(out.shape[0], -1)
                out = lm_triton_d256_attn_varlen(
                    query, key, value, packed_seq_params.cu_seqlens_q, softmax_scale=scale,
                )
                return out.reshape(out.shape[0], -1)
            return super().forward(
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
            )

    _LM_TRITON_CLS = LmTritonD256TEDotProductAttention
    return _LM_TRITON_CLS
