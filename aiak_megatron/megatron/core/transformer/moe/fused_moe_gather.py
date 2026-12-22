"""Gather-based MoE token permutation backward and unpermutation (OV_2_5_OPT_MOE_GATHER_FUSION=1, with
OV_2_5_OPT_MOE_SYNC_FREE_SELECT=1), for the alltoall dispatcher's unfused dropless path.

Upstream (moe_utils.permute / unpermute, unfused):
  permute:    permuted = tokens.index_select(0, sorted_indices)          backward: index_add_ (bf16 atomics)
  unpermute:  out = zeros.scatter_add_(0, idx, y * permuted_probs[:, None])   (bf16 products, bf16 atomic adds)
              backward: gather of the gradient, two broadcast multiplies and a sum over the hidden size.
Here every token's k copies are found through `inv` ([num_tokens, k], the positions of token t's copies in expert
order, from a stable sort of sorted_indices), and each direction is one gather kernel without atomics:
  permute backward:     d_tokens[t] = bf16( sum_j d_permuted[inv[t, j]] )                     (fp32 sum)
  unpermute forward:    out[t]      = bf16( sum_j bf16(y[inv[t, j]] * pp[inv[t, j]]) )         (fp32 sum)
  unpermute backward:   d_y[p]      = bf16(g[t(p)] * pp[p])                                    (as upstream)
                        d_pp[p]     = bf16( sum_h bf16(g[t(p), h] * y[p, h]) )                 (fp32 sum)
The forward permute itself stays index_select (bitwise upstream). The sums are in fp32 in a fixed order instead of
bf16 atomics in arbitrary order: deterministic, not bitwise (tier N1).
"""
import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("OV_2_5_OPT_MOE_GATHER_FUSION") == "1"


@triton.jit
def _rne_bf16(x):
    b = x.to(tl.int32, bitcast=True)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & -65536
    return b.to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["n_rows"])
def _sum_rows_kernel(src_ptr, inv_ptr, out_ptr, n_rows, H: tl.constexpr, K: tl.constexpr, BLOCK_H: tl.constexpr):
    """out[t] = bf16(sum_j src[inv[t, j]]) (fp32 accumulation, j ascending)."""
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    cols = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    m = cols < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for j in range(K):
        p = tl.load(inv_ptr + t * K + j)
        acc += tl.load(src_ptr + p * H + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16), mask=m)


@triton.jit(do_not_specialize=["n_rows"])
def _unpermute_fwd_kernel(y_ptr, pp_ptr, inv_ptr, out_ptr, n_rows, H: tl.constexpr, K: tl.constexpr,
                          BLOCK_H: tl.constexpr):
    """out[t] = bf16(sum_j bf16(y[p_j] * pp[p_j])), p_j = inv[t, j]."""
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    cols = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    m = cols < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for j in range(K):
        p = tl.load(inv_ptr + t * K + j)
        w = tl.load(pp_ptr + p).to(tl.float32)
        y = tl.load(y_ptr + p * H + cols, mask=m, other=0.0).to(tl.float32)
        acc += _rne_bf16(y * w)
    tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16), mask=m)


@triton.jit(do_not_specialize=["n_rows"])
def _unpermute_bwd_kernel(g_ptr, y_ptr, pp_ptr, idx_ptr, dy_ptr, dpp_ptr, n_rows, H: tl.constexpr,
                          BLOCK_H: tl.constexpr):
    """One permuted row p: d_y[p] = bf16(g[t] * pp[p]); d_pp[p] = bf16(sum_h bf16(g[t, h] * y[p, h])), t = idx[p]."""
    p = tl.program_id(0).to(tl.int64)
    t = tl.load(idx_ptr + p)
    w = tl.load(pp_ptr + p).to(tl.float32)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        cols = h0 + tl.arange(0, BLOCK_H)
        m = cols < H
        g = tl.load(g_ptr + t * H + cols, mask=m, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + p * H + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(dy_ptr + p * H + cols, _rne_bf16(g * w).to(tl.bfloat16), mask=m)
        acc += _rne_bf16(g * y)
    tl.store(dpp_ptr + p, tl.sum(acc, axis=0).to(tl.bfloat16))


_BLOCK_H = 1024


def inverse_positions(sorted_indices, num_tokens, topk):
    """[num_tokens, topk] int64: positions of each token's copies in the permuted (expert-major) order."""
    return torch.sort(sorted_indices, stable=True).indices.view(num_tokens, topk)


class GatherPermute(torch.autograd.Function):
    """tokens.index_select(0, sorted_indices) with a gather-sum backward over each token's k copies."""

    @staticmethod
    def forward(ctx, tokens, sorted_indices, inv):
        ctx.save_for_backward(inv)
        ctx.shape = tokens.shape
        return tokens.index_select(0, sorted_indices)

    @staticmethod
    def backward(ctx, g):
        (inv,) = ctx.saved_tensors
        T, H = ctx.shape
        g = g.contiguous()
        out = torch.empty((T, H), dtype=g.dtype, device=g.device)
        if T:
            _sum_rows_kernel[(T, triton.cdiv(H, _BLOCK_H))](g, inv, out, T, H=H, K=inv.shape[1], BLOCK_H=_BLOCK_H)
        return out, None, None


class GatherUnpermute(torch.autograd.Function):
    """sum over each token's k expert outputs weighted by their (already gathered) probs."""

    @staticmethod
    def forward(ctx, y, pp, sorted_indices, inv, restore_shape):
        y = y.contiguous()
        T, H = restore_shape
        out = torch.empty((T, H), dtype=y.dtype, device=y.device)
        if T:
            _unpermute_fwd_kernel[(T, triton.cdiv(H, _BLOCK_H))](y, pp, inv, out, T, H=H, K=inv.shape[1],
                                                                  BLOCK_H=_BLOCK_H)
        ctx.save_for_backward(y, pp, sorted_indices)
        return out

    @staticmethod
    def backward(ctx, g):
        y, pp, idx = ctx.saved_tensors
        g = g.contiguous()
        N, H = y.shape
        dy = torch.empty_like(y)
        dpp = torch.empty_like(pp)
        if N:
            _unpermute_bwd_kernel[(N,)](g, y, pp, idx, dy, dpp, N, H=H, BLOCK_H=_BLOCK_H)
        return dy, dpp, None, None, None


def usable(tokens_or_y, dtype=torch.bfloat16):
    return tokens_or_y.is_cuda and tokens_or_y.dtype == dtype and tokens_or_y.dim() == 2
