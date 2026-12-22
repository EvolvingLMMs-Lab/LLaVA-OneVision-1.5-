"""Fused Triton MoE top-k (E=256, K=8) + softmax + masked-gate/map output (OV_2_5_OPT_MOE_FAST_TOPK=1).

Replaces PyTorch's slow sbtopk::gatherTopK plus the redundant full-matrix casts,
zeros_like allocations, and scatters in moe_utils.topk_softmax_with_capacity with
coalesced register-resident 2D Triton kernels.
Deterministic (zero atomics, zero overlapping stores), zero extra memory, fp32 softmax math.
"""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T"])
def _topk256_k8_softmax_fwd_kernel(
    Logits_ptr,
    Gates_ptr,
    Map_ptr,
    Idx_ptr,
    Vals_ptr,
    T,
    SCALE,
    HAS_SCALE: tl.constexpr,
    PRE_SOFTMAX: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T
    t64 = offs_t.to(tl.int64)
    T64 = T.to(tl.int64)
    offs_e = tl.arange(0, E)
    neg_inf = float("-inf")

    row = tl.load(
        Logits_ptr + t64[:, None] * E + offs_e[None, :],
        mask=t_mask[:, None],
        other=neg_inf,
    ).to(tl.float32)

    if PRE_SOFTMAX:
        rmax = tl.max(row, axis=1, keep_dims=True)
        ex = tl.exp(row - rmax)
        row = ex / tl.sum(ex, axis=1, keep_dims=True)
        work = row.to(Gates_ptr.dtype.element_ty).to(tl.float32)
    else:
        work = row

    selected = tl.zeros((BLOCK_T, E), dtype=tl.int1)
    max_v = tl.zeros((BLOCK_T, 1), dtype=tl.float32)

    for j in tl.static_range(K):
        v, idx = tl.max(work, axis=1, return_indices=True)
        if j == 0:
            max_v = v[:, None]
        is_pick = offs_e[None, :] == idx[:, None]
        selected = selected | is_pick
        work = tl.where(is_pick, neg_inf, work)
        if not PRE_SOFTMAX:
            tl.store(Idx_ptr + j * T64 + t64, idx.to(tl.int32), mask=t_mask)
            tl.store(Vals_ptr + j * T64 + t64, v, mask=t_mask)

    if PRE_SOFTMAX:
        vals_out = row.to(Gates_ptr.dtype.element_ty)
        if HAS_SCALE:
            vals_out = (vals_out.to(tl.float32) * SCALE).to(Gates_ptr.dtype.element_ty)
        out_g = tl.where(selected, vals_out, tl.zeros((BLOCK_T, E), dtype=Gates_ptr.dtype.element_ty))
    else:
        shifted = tl.where(selected, row - max_v, 0.0)
        ex_sel = tl.where(selected, tl.exp(shifted), 0.0)
        denom = tl.sum(ex_sel, axis=1, keep_dims=True)
        probs_row = (ex_sel / denom).to(Gates_ptr.dtype.element_ty)
        if HAS_SCALE:
            probs_row = (probs_row.to(tl.float32) * SCALE).to(Gates_ptr.dtype.element_ty)
        out_g = tl.where(selected, probs_row, tl.zeros((BLOCK_T, E), dtype=Gates_ptr.dtype.element_ty))

    tl.store(
        Gates_ptr + t64[:, None] * E + offs_e[None, :],
        out_g,
        mask=t_mask[:, None],
    )
    tl.store(
        Map_ptr + t64[:, None] * E + offs_e[None, :],
        selected,
        mask=t_mask[:, None],
    )


@triton.jit(do_not_specialize=["T"])
def _topk256_k8_post_softmax_bwd_kernel(
    dGates_ptr,
    Idx_ptr,
    Vals_ptr,
    dLogits_ptr,
    T,
    SCALE,
    HAS_SCALE: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T
    t64 = offs_t.to(tl.int64)
    T64 = T.to(tl.int64)
    offs_k = tl.arange(0, K)[:, None]

    idxs = tl.load(Idx_ptr + offs_k * T64 + t64[None, :], mask=t_mask[None, :], other=0).to(tl.int64)
    vals = tl.load(Vals_ptr + offs_k * T64 + t64[None, :], mask=t_mask[None, :], other=0.0)
    dg = tl.load(dGates_ptr + t64[None, :] * E + idxs, mask=t_mask[None, :], other=0.0).to(tl.float32)

    vmax = tl.max(vals, axis=0, keep_dims=True)
    ex = tl.exp(vals - vmax)
    p = ex / tl.sum(ex, axis=0, keep_dims=True)
    if HAS_SCALE:
        dg = dg * SCALE
    dot = tl.sum(p * dg, axis=0, keep_dims=True)
    d_scores = p * (dg - dot)
    tl.store(
        dLogits_ptr + t64[None, :] * E + idxs,
        d_scores.to(dLogits_ptr.dtype.element_ty),
        mask=t_mask[None, :],
    )


@triton.jit(do_not_specialize=["T"])
def _topk256_k8_pre_softmax_bwd_kernel(
    Logits_ptr,
    Map_ptr,
    dGates_ptr,
    dLogits_ptr,
    T,
    SCALE,
    HAS_SCALE: tl.constexpr,
    E: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T
    t64 = offs_t.to(tl.int64)
    offs_e = tl.arange(0, E)

    row = tl.load(
        Logits_ptr + t64[:, None] * E + offs_e[None, :],
        mask=t_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    rmax = tl.max(row, axis=1, keep_dims=True)
    ex = tl.exp(row - rmax)
    s = ex / tl.sum(ex, axis=1, keep_dims=True)

    m = tl.load(
        Map_ptr + t64[:, None] * E + offs_e[None, :],
        mask=t_mask[:, None],
        other=0,
    ).to(tl.int1)
    dg = tl.load(
        dGates_ptr + t64[:, None] * E + offs_e[None, :],
        mask=t_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    if HAS_SCALE:
        dg = dg * SCALE
    dg = tl.where(m, dg, 0.0)
    dot = tl.sum(s * dg, axis=1, keep_dims=True)
    d_row = s * (dg - dot)

    tl.store(
        dLogits_ptr + t64[:, None] * E + offs_e[None, :],
        d_row.to(dLogits_ptr.dtype.element_ty),
        mask=t_mask[:, None],
    )


class _FastTopk256K8SoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, out_dtype, use_pre_softmax: bool, scaling_factor, block_t: int = 8, num_warps: int = 4):
        T, E = logits.shape
        x = logits.contiguous()
        gates = torch.empty((T, E), device=x.device, dtype=out_dtype)
        rmap = torch.empty((T, E), device=x.device, dtype=torch.bool)
        if use_pre_softmax:
            idx = torch.empty((1,), device=x.device, dtype=torch.int32)
            vals = torch.empty((1,), device=x.device, dtype=torch.float32)
        else:
            idx = torch.empty((8, T), device=x.device, dtype=torch.int32)
            vals = torch.empty((8, T), device=x.device, dtype=torch.float32)
        has_scale = scaling_factor is not None
        scale = float(scaling_factor) if has_scale else 1.0
        if T > 0:
            _topk256_k8_softmax_fwd_kernel[(triton.cdiv(T, block_t),)](
                x, gates, rmap, idx, vals, T, scale,
                HAS_SCALE=has_scale, PRE_SOFTMAX=use_pre_softmax,
                E=256, K=8, BLOCK_T=block_t, num_warps=num_warps,
            )
        if use_pre_softmax:
            ctx.save_for_backward(x, rmap)
        else:
            ctx.save_for_backward(idx, vals)
        ctx.logits_dtype = logits.dtype
        ctx.use_pre_softmax = use_pre_softmax
        ctx.has_scale = has_scale
        ctx.scale = scale
        ctx.mark_non_differentiable(rmap)
        return gates, rmap

    @staticmethod
    def backward(ctx, d_gates, _d_rmap):
        dg = d_gates.contiguous()
        T, E = dg.shape
        if ctx.use_pre_softmax:
            d_logits = torch.empty((T, E), device=dg.device, dtype=ctx.logits_dtype)
            if T > 0:
                x, rmap = ctx.saved_tensors
                _topk256_k8_pre_softmax_bwd_kernel[(triton.cdiv(T, 8),)](
                    x, rmap, dg, d_logits, T, ctx.scale,
                    HAS_SCALE=ctx.has_scale, E=256, BLOCK_T=8, num_warps=8,
                )
        else:
            d_logits = torch.zeros((T, E), device=dg.device, dtype=ctx.logits_dtype)
            if T > 0:
                idx, vals = ctx.saved_tensors
                _topk256_k8_post_softmax_bwd_kernel[(triton.cdiv(T, 64),)](
                    dg, idx, vals, d_logits, T, ctx.scale,
                    HAS_SCALE=ctx.has_scale, E=256, K=8, BLOCK_T=64, num_warps=4,
                )
        return d_logits, None, None, None, None, None


def fast_topk256_k8_softmax(logits, ori_dtype, use_pre_softmax: bool, scaling_factor, block_t: int = 8, num_warps: int = 4):
    out_dtype = ori_dtype if ori_dtype is not None else logits.dtype
    gates, rmap = _FastTopk256K8SoftmaxFn.apply(logits, out_dtype, use_pre_softmax, scaling_factor, block_t, num_warps)
    tokens_per_expert = rmap.sum(dim=0)
    return gates, rmap, tokens_per_expert
