"""Cache GDN output `o` across activation checkpointing (OV_2_5_OPT_CACHE_GDN_FWD=1).

Bitwise identical (Tier N0) to recomputing chunk_gated_delta_rule_fwd:
  - During the no_grad checkpoint forward, caches detached `o` (~8 KB/tok, e.g. ~320 MB/layer
    at T=40k) under a strict per-rank live byte budget (OV_2_5_OPT_CACHE_GDN_BUDGET_GIB,
    default 6.5 GiB -> ~20 of 30 GDN layers at T=40k, keeping peak HBM bounded).
  - During checkpoint recomputation, skips recompute_w_u_fwd, chunk_gated_delta_rule_fwd_h,
    and chunk_fwd_o, computing only l2norm_fwd, chunk_local_cumsum, and the fast sm100-tuned
    kkt_solve needed by chunk_gated_delta_rule_bwd.
"""

import os
import torch
import triton

from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.gated_delta_rule.chunk import (
    chunk_gated_delta_rule_bwd,
    chunk_gated_delta_rule_fwd_intra,
)
chunk_gated_delta_rule_fwd_kkt_solve_kernel = (
    chunk_gated_delta_rule_fwd_intra.__globals__["chunk_gated_delta_rule_fwd_kkt_solve_kernel"]
)
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard

_LIVE_CACHE_BYTES = 0


def _clear_module_cache(module):
    global _LIVE_CACHE_BYTES
    old = getattr(module, "_cached_gdn_o", None)
    if old is not None:
        module._cached_gdn_o = None
        _LIVE_CACHE_BYTES = max(0, _LIVE_CACHE_BYTES - old[2])
    return old


def _kkt_solve_only(k, g_cum, beta, cu_seqlens, chunk_indices):
    B, T, H, K, HV = *k.shape, beta.shape[2]
    BT = 64
    BC = 16
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    A = torch.zeros(B, T, HV, BT, device=k.device, dtype=k.dtype)
    chunk_gated_delta_rule_fwd_kkt_solve_kernel[(NT, B * HV)](
        k=k, g=g_cum, beta=beta, A=A,
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
        T=T, H=H, HV=HV, K=K, BT=BT, BC=BC,
    )
    return A


class _CachedOChunkGatedDeltaRuleFn(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        o_cached: torch.Tensor,
        scale: float,
        cu_seqlens: torch.Tensor | None,
        cu_seqlens_cpu: torch.Tensor | None,
        use_qk_l2norm: bool,
    ):
        q_rstd, k_rstd = None, None
        if use_qk_l2norm:
            q_n, q_rstd = l2norm_fwd(q)
            k_n, k_rstd = l2norm_fwd(k)
        else:
            q_n, k_n = q, k
        chunk_indices = None
        if cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
        g_cum = chunk_local_cumsum(
            g, chunk_size=64, scale=RCP_LN2,
            cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
        )
        A = _kkt_solve_only(k_n, g_cum, beta, cu_seqlens, chunk_indices)
        ctx.save_for_backward(
            q_n, q_rstd, k_n, k_rstd, v, g_cum, beta, A, cu_seqlens, chunk_indices,
        )
        ctx.scale = scale
        ctx.use_qk_l2norm = use_qk_l2norm
        ctx.q_dtype = q.dtype
        ctx.k_dtype = k.dtype
        ctx.v_dtype = v.dtype
        ctx.g_dtype = g.dtype
        ctx.beta_dtype = beta.dtype
        return o_cached.view_as(o_cached)

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor):
        q_n, q_rstd, k_n, k_rstd, v, g_cum, beta, A, cu_seqlens, chunk_indices = ctx.saved_tensors
        dq, dk, dv, db, dg, _, _, _ = chunk_gated_delta_rule_bwd(
            q=q_n, k=k_n, v=v, g=g_cum, beta=beta, A=A,
            scale=ctx.scale, initial_state=None, do=do, dht=None,
            cu_seqlens=cu_seqlens, cp_context=None,
            chunk_indices=chunk_indices, state_v_first=False,
            use_gate_in_kernel=False, g_input=None, A_log=None, dt_bias=None,
        )
        if ctx.use_qk_l2norm:
            dq = l2norm_bwd(q_n, q_rstd, dq)
            dk = l2norm_bwd(k_n, k_rstd, dk)
        return (
            dq.to(ctx.q_dtype),
            dk.to(ctx.k_dtype),
            dv.to(ctx.v_dtype),
            dg.to(ctx.g_dtype),
            db.to(ctx.beta_dtype),
            None, None, None, None, None,
        )


def cached_chunk_gated_delta_rule(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    use_qk_l2norm: bool,
    cu_seqlens,
    cu_seqlens_cpu,
    fallback_fn,
):
    """Drop-in cached wrapper for chunk_gated_delta_rule inside checkpointed GatedDeltaNet."""
    global _LIVE_CACHE_BYTES
    scale = query.shape[-1] ** -0.5
    T = query.shape[1]

    if not torch.is_grad_enabled():
        _clear_module_cache(module)
        o, _ = fallback_fn(
            query, key, value, g=g, beta=beta,
            initial_state=None, output_final_state=False,
            use_qk_l2norm_in_kernel=use_qk_l2norm,
            cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu,
        )
        budget = int(float(os.environ.get("OV_2_5_OPT_CACHE_GDN_BUDGET_GIB", "6.5")) * (1024 ** 3))
        o_bytes = o.numel() * o.element_size()
        if _LIVE_CACHE_BYTES + o_bytes <= budget:
            module._cached_gdn_o = (T, o.detach(), o_bytes)
            _LIVE_CACHE_BYTES += o_bytes
        return o

    cached = _clear_module_cache(module)
    if cached is not None:
        T_c, o_c, _ = cached
        if T_c == T:
            return _CachedOChunkGatedDeltaRuleFn.apply(
                query, key, value, g, beta,
                o_c.detach(), scale, cu_seqlens, cu_seqlens_cpu, use_qk_l2norm,
            )

    out, _ = fallback_fn(
        query, key, value, g=g, beta=beta,
        initial_state=None, output_final_state=False,
        use_qk_l2norm_in_kernel=use_qk_l2norm,
        cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu,
    )
    return out
