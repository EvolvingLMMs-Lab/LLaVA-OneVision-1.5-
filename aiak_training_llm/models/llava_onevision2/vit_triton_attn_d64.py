"""Blackwell (sm100) TMA Triton non-causal varlen FlashAttention for ViT head_dim=64.

Opt-in via OV_2_5_OPT_VIT_TRITON_ATTN=1.

Motivation:
  On B200 (sm100), ViT attention (non-causal THD varlen bf16, head_dim=64, H=16 in
  Local-TP or H=4 in TP4-no-SP) falls back to flash-attn 2 (sm80 kernels, 7.98 s / 3 it =
  21.5% of GPU time in R11 profile), while cuDNN 9.20 incurs a ~450 us floor on <=2500p
  chunks and per-resolution execution-plan JIT overhead on packed variable-resolution bins.
  This module provides a single-binary TMA-accelerated Triton 3.7 kernel (tcgen05 MMA) for
  non-causal THD varlen bf16 attention with D=64:
    - Zero per-resolution compilation or plan-cache overhead (1 PTX binary for all shapes).
    - Zero host synchronization (GPU tile table cached per cu_seqlens object across all 24
      ViT layers).
    - Deterministic 2-kernel backward (zero atomics, works identically in det and default).
    - Split full-interior / tail loops for branchless inner pipelining.
"""

import math
import os

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

_RCP_LN2 = 1.4426950408889634


@triton.jit(do_not_specialize=["num_seqs", "max_tiles"])
def _vit_build_tile_table_kernel(
    CuSeqlens,
    TileStart,
    TileEnd,
    TileLocal,
    num_seqs,
    max_tiles,
    BLOCK: tl.constexpr,
):
    tid = 0
    for b in range(num_seqs):
        s0 = tl.load(CuSeqlens + b)
        s1 = tl.load(CuSeqlens + b + 1)
        slen = s1 - s0
        if slen > 0:
            nt = (slen + BLOCK - 1) // BLOCK
            for t in range(nt):
                tl.store(TileStart + tid, s0)
                tl.store(TileEnd + tid, s1)
                tl.store(TileLocal + tid, t * BLOCK)
                tid += 1
    while tid < max_tiles:
        tl.store(TileStart + tid, 0)
        tl.store(TileEnd + tid, -1)
        tl.store(TileLocal + tid, 0)
        tid += 1


# 1-entry cache per BLOCK keyed by Python object identity of cu_seqlens (reused across all 24 ViT layers)
_TILE_CACHE = {}


def _build_tiles_cached(cu_seqlens: torch.Tensor, T: int, block: int):
    entry = _TILE_CACHE.get(block)
    if entry is not None and entry[0] is cu_seqlens and entry[1] == T:
        return entry[2], entry[3], entry[4], entry[5]
    num_seqs = int(cu_seqlens.numel()) - 1
    max_tiles = (T + block - 1) // block + num_seqs
    dev = cu_seqlens.device
    t_start = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
    t_end = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
    t_local = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
    _vit_build_tile_table_kernel[(1,)](
        cu_seqlens, t_start, t_end, t_local,
        num_seqs, max_tiles,
        BLOCK=block, num_warps=1,
    )
    _TILE_CACHE[block] = (cu_seqlens, T, t_start, t_end, t_local, max_tiles)
    return t_start, t_end, t_local, max_tiles


@triton.jit(do_not_specialize=["H"])
def _vit_fwd_tma_d64_kernel(
    Q_desc, K_desc, V_desc, O_ptr, Lse_ptr,
    TileStart, TileEnd, TileLocal,
    H, sm_scale_log2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGES: tl.constexpr,
):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)

    seq_end = tl.load(TileEnd + pid_t)
    if seq_end < 0:
        return
    seq_start = tl.load(TileStart + pid_t)
    local_m = tl.load(TileLocal + pid_t)
    seq_len = seq_end - seq_start

    m_start = seq_start + local_m
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, 64)
    mask_m = offs_m < seq_end

    q = Q_desc.load([m_start, h, 0]).reshape(BLOCK_M, 64)

    acc = tl.zeros([BLOCK_M, 64], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    full_end = (seq_len // BLOCK_N) * BLOCK_N
    for k_loc in tl.range(0, full_end, BLOCK_N, num_stages=STAGES):
        k_start = seq_start + k_loc
        k = K_desc.load([k_start, h, 0]).reshape(BLOCK_N, 64)
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = V_desc.load([k_start, h, 0]).reshape(BLOCK_N, 64)
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij

    if full_end < seq_len:
        k_start = seq_start + full_end
        k_pos = k_start + offs_n
        valid_k = k_pos < seq_end
        k = K_desc.load([k_start, h, 0]).reshape(BLOCK_N, 64)
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        qk = tl.where(valid_k[None, :], qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(valid_k[None, :], p, 0.0)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = V_desc.load([k_start, h, 0]).reshape(BLOCK_N, 64)
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij

    inv_l = tl.where(mask_m, 1.0 / l_i, 0.0)
    lse = m_i + tl.math.log2(tl.where(mask_m, l_i, 1.0))
    out = (acc * inv_l[:, None]).to(tl.bfloat16)

    row_off = offs_m.to(tl.int64) * H + h
    tl.store(O_ptr + row_off[:, None] * 64 + offs_d[None, :], out, mask=mask_m[:, None])
    tl.store(Lse_ptr + row_off, lse, mask=mask_m)


@triton.jit(do_not_specialize=["N_ROWS"])
def _vit_bwd_delta_d64_kernel(O_ptr, dO_ptr, Delta_ptr, N_ROWS, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    offs_r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_d = tl.arange(0, 64)
    mask_r = offs_r < N_ROWS
    ptrs = offs_r.to(tl.int64)[:, None] * 64 + offs_d[None, :]
    o = tl.load(O_ptr + ptrs, mask=mask_r[:, None], other=0.0).to(tl.float32)
    do = tl.load(dO_ptr + ptrs, mask=mask_r[:, None], other=0.0).to(tl.float32)
    tl.store(Delta_ptr + offs_r, tl.sum(o * do, 1), mask=mask_r)


@triton.jit(do_not_specialize=["H"])
def _vit_bwd_dkdv_tma_d64_kernel(
    Q_desc, K_desc, V_desc, dO_desc, Lse_ptr, Delta_ptr,
    dK_ptr, dV_ptr,
    TileStart, TileEnd, TileLocal,
    H, sm_scale, sm_scale_log2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGES: tl.constexpr,
):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)

    seq_end = tl.load(TileEnd + pid_t)
    if seq_end < 0:
        return
    seq_start = tl.load(TileStart + pid_t)
    local_n = tl.load(TileLocal + pid_t)
    seq_len = seq_end - seq_start

    n_start = seq_start + local_n
    offs_n = n_start + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, 64)
    mask_n = offs_n < seq_end

    k = K_desc.load([n_start, h, 0]).reshape(BLOCK_N, 64)
    v = V_desc.load([n_start, h, 0]).reshape(BLOCK_N, 64)
    dk = tl.zeros([BLOCK_N, 64], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, 64], dtype=tl.float32)

    full_q_end = (seq_len // BLOCK_M) * BLOCK_M
    for q_loc in tl.range(0, full_q_end, BLOCK_M, num_stages=STAGES):
        q_start = seq_start + q_loc
        q_pos = q_start + offs_m
        q_off = q_pos.to(tl.int64) * H + h
        lse = tl.load(Lse_ptr + q_off)
        delta = tl.load(Delta_ptr + q_off)
        q = Q_desc.load([q_start, h, 0]).reshape(BLOCK_M, 64)
        do = dO_desc.load([q_start, h, 0]).reshape(BLOCK_M, 64)

        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        p = tl.math.exp2(qk - lse[:, None])
        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk = tl.dot(tl.trans(ds.to(tl.bfloat16)), q, dk)

    if full_q_end < seq_len:
        q_start = seq_start + full_q_end
        q_pos = q_start + offs_m
        valid_q = q_pos < seq_end
        q_off = q_pos.to(tl.int64) * H + h
        lse = tl.load(Lse_ptr + q_off, mask=valid_q, other=0.0)
        delta = tl.load(Delta_ptr + q_off, mask=valid_q, other=0.0)
        q = Q_desc.load([q_start, h, 0]).reshape(BLOCK_M, 64)
        do = dO_desc.load([q_start, h, 0]).reshape(BLOCK_M, 64)

        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        p = tl.math.exp2(qk - lse[:, None])
        p = tl.where(valid_q[:, None], p, 0.0)
        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        ds = tl.where(valid_q[:, None], ds, 0.0)
        dk = tl.dot(tl.trans(ds.to(tl.bfloat16)), q, dk)

    out_off = offs_n.to(tl.int64) * H + h
    out_ptrs = out_off[:, None] * 64 + offs_d[None, :]
    tl.store(dK_ptr + out_ptrs, (dk * sm_scale).to(tl.bfloat16), mask=mask_n[:, None])
    tl.store(dV_ptr + out_ptrs, dv.to(tl.bfloat16), mask=mask_n[:, None])


@triton.jit(do_not_specialize=["H"])
def _vit_bwd_dq_tma_d64_kernel(
    Q_desc, K_desc, V_desc, dO_desc, Lse_ptr, Delta_ptr, dQ_ptr,
    TileStart, TileEnd, TileLocal,
    H, sm_scale, sm_scale_log2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGES: tl.constexpr,
):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)

    seq_end = tl.load(TileEnd + pid_t)
    if seq_end < 0:
        return
    seq_start = tl.load(TileStart + pid_t)
    local_m = tl.load(TileLocal + pid_t)
    seq_len = seq_end - seq_start

    m_start = seq_start + local_m
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, 64)
    mask_m = offs_m < seq_end

    q_off = offs_m.to(tl.int64) * H + h
    lse = tl.load(Lse_ptr + q_off, mask=mask_m, other=0.0)
    delta = tl.load(Delta_ptr + q_off, mask=mask_m, other=0.0)
    q = Q_desc.load([m_start, h, 0]).reshape(BLOCK_M, 64)
    do = dO_desc.load([m_start, h, 0]).reshape(BLOCK_M, 64)
    dq = tl.zeros([BLOCK_M, 64], dtype=tl.float32)

    full_k_end = (seq_len // BLOCK_N) * BLOCK_N
    for k_loc in tl.range(0, full_k_end, BLOCK_N, num_stages=STAGES):
        k_start = seq_start + k_loc
        k = K_desc.load([k_start, h, 0]).reshape(BLOCK_N, 64)
        v = V_desc.load([k_start, h, 0]).reshape(BLOCK_N, 64)
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        p = tl.math.exp2(qk - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq = tl.dot(ds.to(tl.bfloat16), k, dq)

    if full_k_end < seq_len:
        k_start = seq_start + full_k_end
        k_pos = k_start + offs_n
        valid_k = k_pos < seq_end
        k = K_desc.load([k_start, h, 0]).reshape(BLOCK_N, 64)
        v = V_desc.load([k_start, h, 0]).reshape(BLOCK_N, 64)
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        p = tl.math.exp2(qk - lse[:, None])
        p = tl.where(valid_k[None, :], p, 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq = tl.dot(ds.to(tl.bfloat16), k, dq)

    tl.store(dQ_ptr + q_off[:, None] * 64 + offs_d[None, :], (dq * sm_scale).to(tl.bfloat16), mask=mask_m[:, None])


class _VitTritonD64AttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, softmax_scale):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        cu = cu_seqlens if cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous() else cu_seqlens.to(torch.int32).contiguous()

        T, H, D = q.shape
        assert D == 64 and k.shape == q.shape and v.shape == q.shape
        o = torch.zeros_like(q)
        lse = torch.empty((T, H), device=q.device, dtype=torch.float32)
        if T == 0:
            ctx.save_for_backward(q, k, v, o, lse, cu)
            ctx.softmax_scale = softmax_scale
            return o

        BM, BN = 128, 128
        t_start, t_end, t_local, max_tiles = _build_tiles_cached(cu, T, BM)
        Qd = TensorDescriptor.from_tensor(q, [BM, 1, 64])
        Kd = TensorDescriptor.from_tensor(k, [BN, 1, 64])
        Vd = TensorDescriptor.from_tensor(v, [BN, 1, 64])
        _vit_fwd_tma_d64_kernel[(max_tiles, H)](
            Qd, Kd, Vd, o, lse,
            t_start, t_end, t_local,
            H, float(softmax_scale) * _RCP_LN2,
            BLOCK_M=BM, BLOCK_N=BN, STAGES=3,
            num_warps=4,
        )
        ctx.save_for_backward(q, k, v, o, lse, cu)
        ctx.softmax_scale = softmax_scale
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, cu = ctx.saved_tensors
        do = do.contiguous()
        T, H, D = q.shape
        if T == 0:
            return torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v), None, None

        softmax_scale = float(ctx.softmax_scale)
        sm_scale_log2 = softmax_scale * _RCP_LN2

        delta = torch.empty((T, H), device=q.device, dtype=torch.float32)
        n_rows = T * H
        _vit_bwd_delta_d64_kernel[(triton.cdiv(n_rows, 64),)](
            o, do, delta, n_rows, BLOCK_R=64, num_warps=4,
        )

        # Shared BLOCK=128 tile table across fwd, dKdV (BN=128), and dQ (BM=128)
        t_start, t_end, t_local, n_tiles = _build_tiles_cached(cu, T, 128)

        # dKdV: BM=64, BN=128, STAGES=2, num_warps=8
        BM_KV, BN_KV = 64, 128
        Qd_kv = TensorDescriptor.from_tensor(q, [BM_KV, 1, 64])
        Kd_kv = TensorDescriptor.from_tensor(k, [BN_KV, 1, 64])
        Vd_kv = TensorDescriptor.from_tensor(v, [BN_KV, 1, 64])
        dOd_kv = TensorDescriptor.from_tensor(do, [BM_KV, 1, 64])
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)
        _vit_bwd_dkdv_tma_d64_kernel[(n_tiles, H)](
            Qd_kv, Kd_kv, Vd_kv, dOd_kv, lse, delta, dk, dv,
            t_start, t_end, t_local,
            H, softmax_scale, sm_scale_log2,
            BLOCK_M=BM_KV, BLOCK_N=BN_KV, STAGES=2,
            num_warps=8,
        )

        # dQ: BM=128, BN=64, STAGES=2, num_warps=8
        BM_Q, BN_Q = 128, 64
        Qd_q = TensorDescriptor.from_tensor(q, [BM_Q, 1, 64])
        Kd_q = TensorDescriptor.from_tensor(k, [BN_Q, 1, 64])
        Vd_q = TensorDescriptor.from_tensor(v, [BN_Q, 1, 64])
        dOd_q = TensorDescriptor.from_tensor(do, [BM_Q, 1, 64])
        dq = torch.zeros_like(q)
        _vit_bwd_dq_tma_d64_kernel[(n_tiles, H)](
            Qd_q, Kd_q, Vd_q, dOd_q, lse, delta, dq,
            t_start, t_end, t_local,
            H, softmax_scale, sm_scale_log2,
            BLOCK_M=BM_Q, BLOCK_N=BN_Q, STAGES=2,
            num_warps=8,
        )
        return dq, dk, dv, None, None


def vit_triton_d64_attn_varlen(q, k, v, cu_seqlens, softmax_scale=None):
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(q.shape[-1])
    return _VitTritonD64AttnFn.apply(q, k, v, cu_seqlens, softmax_scale)


_VIT_TRITON_CLS = None


def make_vit_triton_d64_attention_class():
    """Return a TEDotProductAttention subclass routing non-causal THD d=64 to Triton TMA."""
    global _VIT_TRITON_CLS
    if _VIT_TRITON_CLS is not None:
        return _VIT_TRITON_CLS

    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from megatron.core.transformer.enums import AttnMaskType

    _min_patches = int(os.environ.get("OV_2_5_OPT_VIT_TRITON_MIN_PATCHES", "3000"))

    class VitTritonD64TEDotProductAttention(TEDotProductAttention):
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
                query.shape[0] >= _min_patches
                and packed_seq_params is not None
                and packed_seq_params.qkv_format == "thd"
                and packed_seq_params.cu_seqlens_q is not None
                and packed_seq_params.cu_seqlens_q_padded is None
                and packed_seq_params.cu_seqlens_kv_padded is None
                and (packed_seq_params.cu_seqlens_kv is None
                     or packed_seq_params.cu_seqlens_kv is packed_seq_params.cu_seqlens_q
                     or packed_seq_params.cu_seqlens_kv.data_ptr() == packed_seq_params.cu_seqlens_q.data_ptr())
                and attention_bias is None
                and (attn_mask_type is None
                     or attn_mask_type == AttnMaskType.no_mask
                     or attn_mask_type == AttnMaskType.padding)
                and self.config.window_size is None
                and self.config.context_parallel_size == 1
                and not self.config.apply_query_key_layer_scaling
                and query.ndim == 3
                and query.shape[-1] == 64
                and query.shape == key.shape
                and query.shape == value.shape
                and query.dtype == torch.bfloat16
                and key.dtype == torch.bfloat16
                and value.dtype == torch.bfloat16
                and getattr(self, "attention_dropout", 0.0) == 0.0
            ):
                scale = getattr(self, "softmax_scale", None)
                if scale is None:
                    scale = 1.0 / math.sqrt(64)
                out = vit_triton_d64_attn_varlen(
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

    _VIT_TRITON_CLS = VitTritonD64TEDotProductAttention
    return _VIT_TRITON_CLS
