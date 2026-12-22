"""Vocab-parallel masked chunked linear cross-entropy with fused Triton CE kernels (OV_2_5_OPT_QUACK_CE=1).

Works for both TP=1 and TP>1 (vocab-parallel shards [V_local, H] covering [v_start, v_end)):
- Filters to active tokens (0 <= label < V_total, skipping labels == -100, typically ~70-85%
  of packed VLM tokens whose loss_mask is 0 and exact gradient is identically 0).
- Computes bf16 F.linear in small chunks (default 4096 active tokens -> ~0.48 GiB logits
  at V_local=62080, vs ~27 GiB of saved fp32 softmax tensors across 32 CE_SEQ_CHUNKS).
- Uses only 2 tiny TP all-reduces total per micro-batch (MAX over m_loc, SUM over
  [l_scaled, t_logit_loc], ~80 KB total) instead of per-chunk reductions.
- Collision-free Triton scatter on strictly-unique active indices guarantees bitwise
  determinism under torch.use_deterministic_algorithms(True).
"""

import os
import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _vp_ce_fwd_local_kernel(
    Logits_ptr, Targets_ptr, M_ptr, L_ptr, TLogit_ptr,
    N, V_local, v_start,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N:
        return
    t_id = tl.load(Targets_ptr + row).to(tl.int64)
    row_base = Logits_ptr + row.to(tl.int64) * V_local

    m = float("-inf")
    l = 0.0
    for v_off in range(0, V_local, BLOCK_V):
        offs = v_off + tl.arange(0, BLOCK_V)
        mask = offs < V_local
        x = tl.load(row_base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        m_blk = tl.max(x, axis=0)
        m_new = tl.maximum(m, m_blk)
        l = l * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new

    tl.store(M_ptr + row, m)
    tl.store(L_ptr + row, l)
    t_loc = t_id - v_start
    if (t_loc >= 0) and (t_loc < V_local):
        t_val = tl.load(row_base + t_loc).to(tl.float32)
    else:
        t_val = 0.0
    tl.store(TLogit_ptr + row, t_val)


@triton.jit
def _vp_ce_bwd_inplace_kernel(
    Logits_ptr, Targets_ptr, DLoss_ptr, Lse_ptr,
    N, V_local, v_start,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N:
        return
    t_id = tl.load(Targets_ptr + row).to(tl.int64)
    dloss = tl.load(DLoss_ptr + row).to(tl.float32)
    lse = tl.load(Lse_ptr + row).to(tl.float32)
    row_base = Logits_ptr + row.to(tl.int64) * V_local

    for v_off in range(0, V_local, BLOCK_V):
        offs = v_off + tl.arange(0, BLOCK_V)
        mask = offs < V_local
        x = tl.load(row_base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        p = tl.exp(x - lse)
        is_t = (v_start + offs.to(tl.int64)) == t_id
        grad = dloss * (p - tl.where(is_t, 1.0, 0.0))
        tl.store(row_base + offs, grad.to(tl.bfloat16), mask=mask)


@triton.jit
def _scatter_rows_bf16_kernel(
    Src, Idx, Dst, N, H: tl.constexpr, BLOCK_H: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    if pid_n >= N:
        return
    dst_row = tl.load(Idx + pid_n).to(tl.int64)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    val = tl.load(Src + pid_n.to(tl.int64) * H + offs_h, mask=mask_h)
    tl.store(Dst + dst_row * H + offs_h, val, mask=mask_h)


@triton.jit
def _scatter_1d_f32_kernel(Src, Idx, Dst, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    idx = tl.load(Idx + offs, mask=mask, other=0).to(tl.int64)
    val = tl.load(Src + offs, mask=mask, other=0.0)
    tl.store(Dst + idx, val, mask=mask)


def _scatter_rows(src: torch.Tensor, idx: torch.Tensor, total_rows: int) -> torch.Tensor:
    dst = torch.zeros((total_rows, src.shape[1]), dtype=src.dtype, device=src.device)
    N, H = src.shape
    if N == 0:
        return dst
    BLOCK_H = 1024
    _scatter_rows_bf16_kernel[(N, triton.cdiv(H, BLOCK_H))](
        src.contiguous(), idx, dst, N, H=H, BLOCK_H=BLOCK_H, num_warps=4,
    )
    return dst


def _scatter_1d_f32(src: torch.Tensor, idx: torch.Tensor, total_rows: int) -> torch.Tensor:
    dst = torch.zeros((total_rows,), dtype=torch.float32, device=src.device)
    N = src.numel()
    if N == 0:
        return dst
    BLOCK = 256
    _scatter_1d_f32_kernel[(triton.cdiv(N, BLOCK),)](
        src.contiguous(), idx, dst, N, BLOCK=BLOCK, num_warps=4,
    )
    return dst


class _MaskedVocabParallelCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_flat, weight, labels_flat, act_idx, chunk_size, tp_rank, tp_size, tp_group):
        T = h_flat.shape[0]
        N = act_idx.shape[0]
        V_local = weight.shape[0]
        v_start = tp_rank * V_local

        if N == 0:
            ctx.save_for_backward(act_idx)
            ctx.T = T
            ctx.H = h_flat.shape[1]
            ctx.h_dtype = h_flat.dtype
            ctx.w_shape = weight.shape
            ctx.w_dtype = weight.dtype
            ctx.N = 0
            return torch.zeros((T,), dtype=torch.float32, device=h_flat.device)

        h_act = h_flat.index_select(0, act_idx).contiguous()
        t_act = labels_flat.index_select(0, act_idx).contiguous()
        m_loc = torch.empty((N,), dtype=torch.float32, device=h_flat.device)
        l_loc = torch.empty((N,), dtype=torch.float32, device=h_flat.device)
        t_logit_loc = torch.empty((N,), dtype=torch.float32, device=h_flat.device)

        for st in range(0, N, chunk_size):
            en = min(st + chunk_size, N)
            nc = en - st
            logits = F.linear(h_act[st:en], weight)
            _vp_ce_fwd_local_kernel[(nc,)](
                logits, t_act[st:en], m_loc[st:en], l_loc[st:en], t_logit_loc[st:en],
                nc, V_local, v_start, BLOCK_V=8192, num_warps=16,
            )

        if tp_size > 1:
            m_max = m_loc.clone()
            dist.all_reduce(m_max, op=dist.ReduceOp.MAX, group=tp_group)
            l_scaled = l_loc * torch.exp(m_loc - m_max)
            buf = torch.stack([l_scaled, t_logit_loc], dim=0)
            dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=tp_group)
            lse_act = m_max + torch.log(buf[0])
            loss_act = lse_act - buf[1]
        else:
            lse_act = m_loc + torch.log(l_loc)
            loss_act = lse_act - t_logit_loc

        loss_full = _scatter_1d_f32(loss_act, act_idx, T)
        ctx.save_for_backward(h_act, weight, t_act, lse_act, act_idx)
        ctx.T = T
        ctx.N = N
        ctx.chunk_size = chunk_size
        ctx.v_start = v_start
        return loss_full

    @staticmethod
    def backward(ctx, dloss_full):
        if ctx.N == 0:
            (act_idx,) = ctx.saved_tensors
            dh = torch.zeros((ctx.T, ctx.H), dtype=ctx.h_dtype, device=act_idx.device)
            dw = torch.zeros(ctx.w_shape, dtype=ctx.w_dtype, device=act_idx.device)
            return dh, dw, None, None, None, None, None, None

        h_act, weight, t_act, lse_act, act_idx = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        N = ctx.N
        V_local = weight.shape[0]
        v_start = ctx.v_start
        dloss_act = dloss_full.reshape(-1).index_select(0, act_idx).contiguous()

        if N <= chunk_size:
            logits = F.linear(h_act, weight)
            _vp_ce_bwd_inplace_kernel[(N,)](
                logits, t_act, dloss_act, lse_act,
                N, V_local, v_start, BLOCK_V=8192, num_warps=16,
            )
            dh_act = logits @ weight
            dw = logits.t() @ h_act
        else:
            dh_act = torch.empty_like(h_act)
            dw_acc = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
            for st in range(0, N, chunk_size):
                en = min(st + chunk_size, N)
                nc = en - st
                hc = h_act[st:en]
                logits = F.linear(hc, weight)
                _vp_ce_bwd_inplace_kernel[(nc,)](
                    logits, t_act[st:en], dloss_act[st:en], lse_act[st:en],
                    nc, V_local, v_start, BLOCK_V=8192, num_warps=16,
                )
                dh_act[st:en] = logits @ weight
                dw_acc.add_(logits.t() @ hc)
            dw = dw_acc.to(weight.dtype)

        dh_full = _scatter_rows(dh_act, act_idx, ctx.T)
        return dh_full, dw, None, None, None, None, None, None


def masked_quack_linear_ce(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """hidden_states: [S, B, H] bf16, weight: [V_local, H] bf16, labels: [B, S] int64 -> [B, S] fp32."""
    from megatron.core import parallel_state

    if chunk_size is None:
        chunk_size = int(os.environ.get("OV_2_5_OPT_QUACK_CE_CHUNK", "4096"))
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    tp_group = parallel_state.get_tensor_model_parallel_group() if tp_size > 1 else None

    S, B, H = hidden_states.shape
    V_total = weight.shape[0] * tp_size
    h_flat = hidden_states.reshape(S * B, H)
    l_flat = labels.transpose(0, 1).reshape(S * B)

    labels_h = getattr(labels, "_opt_host", None)
    if labels_h is not None:
        lh = labels_h.transpose(0, 1).reshape(S * B)
        act_h = ((lh >= 0) & (lh < V_total)).nonzero(as_tuple=False).view(-1)
        act_idx = act_h.pin_memory().to(hidden_states.device, non_blocking=True)
    else:
        act_idx = ((l_flat >= 0) & (l_flat < V_total)).nonzero(as_tuple=False).view(-1)

    loss_flat = _MaskedVocabParallelCEFn.apply(
        h_flat, weight, l_flat, act_idx, chunk_size, tp_rank, tp_size, tp_group
    )
    return loss_flat.view(S, B).transpose(0, 1).contiguous()
