"""DP-balanced Blackwell TMA Triton d=256 LM full-attention (OV_2_5_OPT_LM_ATTN_DP_BALANCE=1).

Motivation:
  On 8x B200 (and 64x GB200), offline-packed bins exhibit up to 12x per-rank skew in LM
  full-attention quadratic work sum(s_i^2) (e.g. >12x max/min across ranks),
  stalling all other ranks at every layer's MoE AllGather barrier.
  This module splits each sub-sequence into 8 independent GQA head-slices (2 Q heads +
  1 KV head, G=2) and schedules all (rank, seq, slice) work items across DP ranks via
  deterministic LPT on quadratic cost L^2 (with a token-count memory safety cap and local
  tie-breaking). All 10 LM full-attention layers reuse one balance plan per iteration
  (computed over gloo_like from packed_seq_params.cu_seqlens_cpu, zero GPU->CPU sync).
  Skips balancing automatically on already-balanced steps (max_cost / mean_cost < 1.15).
"""

from dataclasses import dataclass
import math
import os
from typing import List, Optional

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from aiak_training_llm.models.qwen3_5.fused_lm_attn_d256 import (
    _fwd_tma_varlen_raw,
    _bwd_tma_varlen_raw,
)

_LM_ATTN_BALANCE_GROUP = None
_TILE_R = 128
_NUM_SLICES = 8  # 16 Q heads / 2 = 8 slices of (2 Q heads, 1 KV head), G=2


def _get_lm_attn_group():
    """Dedicated NCCL communicator matching the data-parallel group (isolated from DDP/EP)."""
    global _LM_ATTN_BALANCE_GROUP
    if _LM_ATTN_BALANCE_GROUP is not None:
        return _LM_ATTN_BALANCE_GROUP
    if not dist.is_initialized():
        return None
    from megatron.core import parallel_state
    dp = parallel_state.get_data_parallel_group()
    if dist.get_world_size(dp) <= 1:
        return None
    mine = tuple(dist.get_process_group_ranks(dp))
    every = [None] * dist.get_world_size()
    dist.all_gather_object(every, mine)
    for ranks in sorted(set(every)):
        g = dist.new_group(list(ranks))
        if ranks == mine:
            _LM_ATTN_BALANCE_GROUP = g
    return _LM_ATTN_BALANCE_GROUP


@triton.jit(do_not_specialize=["num_tiles"])
def _pack_qkv_kernel(
    Q_ptr, K_ptr, V_ptr, Out_ptr,
    TileSeg_ptr, TileOff_ptr,
    SegSrc_ptr, SegDst_ptr, SegLen_ptr, SegSl_ptr,
    num_tiles,
    TILE_R: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= num_tiles:
        return
    seg = tl.load(TileSeg_ptr + pid)
    off = tl.load(TileOff_ptr + pid)
    src_s = tl.load(SegSrc_ptr + seg)
    dst_s = tl.load(SegDst_ptr + seg)
    slen = tl.load(SegLen_ptr + seg)
    sl = tl.load(SegSl_ptr + seg)
    hkv = sl >> 2
    hq0 = sl << 1
    hq1 = hq0 + 1

    offs_d = tl.arange(0, 256)
    n_rows = tl.minimum(TILE_R, slen - off)
    for t in range(n_rows):
        sr = (src_s + off + t).to(tl.int64)
        dr = (dst_s + off + t).to(tl.int64)
        q0 = tl.load(Q_ptr + (sr * 16 + hq0) * 256 + offs_d)
        q1 = tl.load(Q_ptr + (sr * 16 + hq1) * 256 + offs_d)
        k0 = tl.load(K_ptr + (sr * 2 + hkv) * 256 + offs_d)
        v0 = tl.load(V_ptr + (sr * 2 + hkv) * 256 + offs_d)
        base = dr * 4 * 256 + offs_d
        tl.store(Out_ptr + base, q0)
        tl.store(Out_ptr + base + 256, q1)
        tl.store(Out_ptr + base + 512, k0)
        tl.store(Out_ptr + base + 768, v0)


@triton.jit(do_not_specialize=["num_tiles"])
def _unpack_o_kernel(
    In_ptr, O_ptr,
    TileSeg_ptr, TileOff_ptr,
    SegSrc_ptr, SegDst_ptr, SegLen_ptr, SegSl_ptr,
    num_tiles,
    TILE_R: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= num_tiles:
        return
    seg = tl.load(TileSeg_ptr + pid)
    off = tl.load(TileOff_ptr + pid)
    src_s = tl.load(SegSrc_ptr + seg)
    dst_s = tl.load(SegDst_ptr + seg)
    slen = tl.load(SegLen_ptr + seg)
    sl = tl.load(SegSl_ptr + seg)
    hq0 = sl << 1
    hq1 = hq0 + 1

    offs_d = tl.arange(0, 256)
    n_rows = tl.minimum(TILE_R, slen - off)
    for t in range(n_rows):
        sr = (src_s + off + t).to(tl.int64)
        dr = (dst_s + off + t).to(tl.int64)
        base = dr * 2 * 256 + offs_d
        o0 = tl.load(In_ptr + base)
        o1 = tl.load(In_ptr + base + 256)
        tl.store(O_ptr + (sr * 16 + hq0) * 256 + offs_d, o0)
        tl.store(O_ptr + (sr * 16 + hq1) * 256 + offs_d, o1)


@triton.jit(do_not_specialize=["num_tiles"])
def _pack_qkvdo_kernel(
    Q_ptr, K_ptr, V_ptr, dO_ptr, Out_ptr,
    TileSeg_ptr, TileOff_ptr,
    SegSrc_ptr, SegDst_ptr, SegLen_ptr, SegSl_ptr,
    num_tiles,
    TILE_R: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= num_tiles:
        return
    seg = tl.load(TileSeg_ptr + pid)
    off = tl.load(TileOff_ptr + pid)
    src_s = tl.load(SegSrc_ptr + seg)
    dst_s = tl.load(SegDst_ptr + seg)
    slen = tl.load(SegLen_ptr + seg)
    sl = tl.load(SegSl_ptr + seg)
    hkv = sl >> 2
    hq0 = sl << 1
    hq1 = hq0 + 1

    offs_d = tl.arange(0, 256)
    n_rows = tl.minimum(TILE_R, slen - off)
    for t in range(n_rows):
        sr = (src_s + off + t).to(tl.int64)
        dr = (dst_s + off + t).to(tl.int64)
        q0 = tl.load(Q_ptr + (sr * 16 + hq0) * 256 + offs_d)
        q1 = tl.load(Q_ptr + (sr * 16 + hq1) * 256 + offs_d)
        k0 = tl.load(K_ptr + (sr * 2 + hkv) * 256 + offs_d)
        v0 = tl.load(V_ptr + (sr * 2 + hkv) * 256 + offs_d)
        do0 = tl.load(dO_ptr + (sr * 16 + hq0) * 256 + offs_d)
        do1 = tl.load(dO_ptr + (sr * 16 + hq1) * 256 + offs_d)
        base = dr * 6 * 256 + offs_d
        tl.store(Out_ptr + base, q0)
        tl.store(Out_ptr + base + 256, q1)
        tl.store(Out_ptr + base + 512, k0)
        tl.store(Out_ptr + base + 768, v0)
        tl.store(Out_ptr + base + 1024, do0)
        tl.store(Out_ptr + base + 1280, do1)


@triton.jit(do_not_specialize=["num_tiles", "T"])
def _unpack_dqdkdv_kernel(
    In_bf16_ptr, In_f32_ptr, dQ_ptr, dKp_ptr, dVp_ptr,
    TileSeg_ptr, TileOff_ptr,
    SegSrc_ptr, SegDst_ptr, SegLen_ptr, SegSl_ptr,
    num_tiles, T,
    TILE_R: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= num_tiles:
        return
    seg = tl.load(TileSeg_ptr + pid)
    off = tl.load(TileOff_ptr + pid)
    src_s = tl.load(SegSrc_ptr + seg)
    dst_s = tl.load(SegDst_ptr + seg)
    slen = tl.load(SegLen_ptr + seg)
    sl = tl.load(SegSl_ptr + seg)
    hkv = sl >> 2
    slot = sl & 3
    hq0 = sl << 1
    hq1 = hq0 + 1

    offs_d = tl.arange(0, 256)
    n_rows = tl.minimum(TILE_R, slen - off)
    slot_stride = T.to(tl.int64) * 2
    for t in range(n_rows):
        sr = (src_s + off + t).to(tl.int64)
        dr = (dst_s + off + t).to(tl.int64)
        base_bf = dr * 6 * 256 + offs_d
        base_f32 = dr * 3 * 256 + offs_d
        dq0 = tl.load(In_bf16_ptr + base_bf)
        dq1 = tl.load(In_bf16_ptr + base_bf + 256)
        dk0 = tl.load(In_f32_ptr + base_f32 + 256)
        dv0 = tl.load(In_f32_ptr + base_f32 + 512)
        tl.store(dQ_ptr + (sr * 16 + hq0) * 256 + offs_d, dq0)
        tl.store(dQ_ptr + (sr * 16 + hq1) * 256 + offs_d, dq1)
        kv_off = (slot.to(tl.int64) * slot_stride + sr * 2 + hkv) * 256 + offs_d
        tl.store(dKp_ptr + kv_off, dk0)
        tl.store(dVp_ptr + kv_off, dv0)


@triton.jit(do_not_specialize=["N"])
def _split_qkv_kernel(In_ptr, Q_ptr, K_ptr, V_ptr, N, TILE_R: tl.constexpr):
    pid = tl.program_id(0)
    r0 = pid * TILE_R
    if r0 >= N:
        return
    offs_d = tl.arange(0, 256)
    n_rows = tl.minimum(TILE_R, N - r0)
    for t in range(n_rows):
        r = (r0 + t).to(tl.int64)
        base = r * 4 * 256 + offs_d
        q0 = tl.load(In_ptr + base)
        q1 = tl.load(In_ptr + base + 256)
        k0 = tl.load(In_ptr + base + 512)
        v0 = tl.load(In_ptr + base + 768)
        tl.store(Q_ptr + (r * 2) * 256 + offs_d, q0)
        tl.store(Q_ptr + (r * 2 + 1) * 256 + offs_d, q1)
        tl.store(K_ptr + r * 256 + offs_d, k0)
        tl.store(V_ptr + r * 256 + offs_d, v0)


@triton.jit(do_not_specialize=["N"])
def _split_qkvdo_kernel(In_ptr, Q_ptr, K_ptr, V_ptr, dO_ptr, N, TILE_R: tl.constexpr):
    pid = tl.program_id(0)
    r0 = pid * TILE_R
    if r0 >= N:
        return
    offs_d = tl.arange(0, 256)
    n_rows = tl.minimum(TILE_R, N - r0)
    for t in range(n_rows):
        r = (r0 + t).to(tl.int64)
        base = r * 6 * 256 + offs_d
        q0 = tl.load(In_ptr + base)
        q1 = tl.load(In_ptr + base + 256)
        k0 = tl.load(In_ptr + base + 512)
        v0 = tl.load(In_ptr + base + 768)
        do0 = tl.load(In_ptr + base + 1024)
        do1 = tl.load(In_ptr + base + 1280)
        tl.store(Q_ptr + (r * 2) * 256 + offs_d, q0)
        tl.store(Q_ptr + (r * 2 + 1) * 256 + offs_d, q1)
        tl.store(K_ptr + r * 256 + offs_d, k0)
        tl.store(V_ptr + r * 256 + offs_d, v0)
        tl.store(dO_ptr + (r * 2) * 256 + offs_d, do0)
        tl.store(dO_ptr + (r * 2 + 1) * 256 + offs_d, do1)


@triton.jit(do_not_specialize=["N"])
def _merge_dqdkdv_kernel(dQ_ptr, dK_ptr, dV_ptr, Out_bf16_ptr, Out_f32_ptr, N, TILE_R: tl.constexpr):
    pid = tl.program_id(0)
    r0 = pid * TILE_R
    if r0 >= N:
        return
    offs_d = tl.arange(0, 256)
    n_rows = tl.minimum(TILE_R, N - r0)
    for t in range(n_rows):
        r = (r0 + t).to(tl.int64)
        dq0 = tl.load(dQ_ptr + (r * 2) * 256 + offs_d)
        dq1 = tl.load(dQ_ptr + (r * 2 + 1) * 256 + offs_d)
        dk0 = tl.load(dK_ptr + r * 256 + offs_d)
        dv0 = tl.load(dV_ptr + r * 256 + offs_d)
        base_bf = r * 6 * 256 + offs_d
        base_f32 = r * 3 * 256 + offs_d
        tl.store(Out_bf16_ptr + base_bf, dq0)
        tl.store(Out_bf16_ptr + base_bf + 256, dq1)
        tl.store(Out_f32_ptr + base_f32 + 256, dk0)
        tl.store(Out_f32_ptr + base_f32 + 512, dv0)


@dataclass
class _LmAttnBalancePlan:
    group: object
    send_splits: List[int]
    recv_splits: List[int]
    total_send: int
    total_recv: int
    T_local: int
    num_tiles: int
    tile_seg: torch.Tensor
    tile_off: torch.Tensor
    seg_src: torch.Tensor
    seg_dst: torch.Tensor
    seg_len: torch.Tensor
    seg_sl: torch.Tensor
    cu_recv: torch.Tensor


def _build_plan_from_seqlens(
    all_seqlens: List[List[int]],
    all_starts: List[List[int]],
    my_rank: int,
    T_local: int,
    device: torch.device,
    group,
    min_imbalance: float = 1.15,
) -> Optional[_LmAttnBalancePlan]:
    world = len(all_seqlens)
    if world <= 1:
        return None
    rank_quad = [sum(l * l for l in sls) for sls in all_seqlens]
    mean_quad = sum(rank_quad) / world
    if mean_quad <= 0 or (max(rank_quad) / mean_quad) < min_imbalance:
        return None

    # Build (owner, seq_idx, slice_idx, start, length) items across all ranks
    items = []
    total_slice_toks = 0
    max_orig_toks = max((sum(sls) for sls in all_seqlens), default=0)
    for r in range(world):
        for i, (st, ln) in enumerate(zip(all_starts[r], all_seqlens[r])):
            if ln <= 0:
                continue
            for sl in range(_NUM_SLICES):
                items.append((r, i, sl, st, ln))
            total_slice_toks += ln * _NUM_SLICES

    # Token cap per GPU prevents any GPU from exceeding max original attention memory
    mean_slice_toks = total_slice_toks / world
    tok_cap = max(int(math.ceil(mean_slice_toks * 1.35)), max_orig_toks * _NUM_SLICES)

    # Deterministic LPT on quadratic cost (length^2), tie-break by (owner, seq_idx, slice_idx)
    items.sort(key=lambda x: (-x[4] * x[4], x[0], x[1], x[2]))

    load_quad = [0] * world
    load_toks = [0] * world
    assigned = {}  # (owner, seq_idx, slice_idx) -> dst_rank

    for r, i, sl, st, ln in items:
        qcost = ln * ln
        # Choose minimum quadratic load respecting tok_cap; prefer owner rank on near-tie
        best_dst = -1
        best_key = None
        for d in range(world):
            if load_toks[d] + ln > tok_cap:
                continue
            # Tiny preference for owner rank to reduce NVLink traffic on ties
            key = (load_quad[d], 0 if d == r else 1, load_toks[d], d)
            if best_key is None or key < best_key:
                best_key = key
                best_dst = d
        if best_dst < 0:
            # Fallback ignoring cap (minimum token load)
            best_dst = min(range(world), key=lambda d: (load_toks[d], load_quad[d], d))
        assigned[(r, i, sl)] = best_dst
        load_quad[best_dst] += qcost
        load_toks[best_dst] += ln

    # Build SEND tables for my_rank, grouped by dst_rank in canonical (seq_idx, slice_idx) order
    send_by_dst = [[] for _ in range(world)]
    for i, (st, ln) in enumerate(zip(all_starts[my_rank], all_seqlens[my_rank])):
        if ln <= 0:
            continue
        for sl in range(_NUM_SLICES):
            dst = assigned[(my_rank, i, sl)]
            send_by_dst[dst].append((st, ln, sl))

    send_splits = [0] * world
    seg_src, seg_dst, seg_len, seg_sl = [], [], [], []
    tile_seg, tile_off = [], []
    cur_dst = 0
    for dst in range(world):
        dst_toks = 0
        for st, ln, sl in send_by_dst[dst]:
            seg_idx = len(seg_src)
            seg_src.append(st)
            seg_dst.append(cur_dst)
            seg_len.append(ln)
            seg_sl.append(sl)
            for off in range(0, ln, _TILE_R):
                tile_seg.append(seg_idx)
                tile_off.append(off)
            cur_dst += ln
            dst_toks += ln
        send_splits[dst] = dst_toks

    # Build RECV splits & cu_recv for my_rank, grouped by src_rank in matching (seq_idx, slice_idx) order
    recv_splits = [0] * world
    cu_recv_list = [0]
    for src in range(world):
        src_toks = 0
        for i, ln in enumerate(all_seqlens[src]):
            if ln <= 0:
                continue
            for sl in range(_NUM_SLICES):
                if assigned[(src, i, sl)] == my_rank:
                    src_toks += ln
                    cu_recv_list.append(cu_recv_list[-1] + ln)
        recv_splits[src] = src_toks

    def _i32(vals):
        return torch.tensor(vals, dtype=torch.int32).to(device=device, non_blocking=True)

    return _LmAttnBalancePlan(
        group=group,
        send_splits=send_splits,
        recv_splits=recv_splits,
        total_send=cur_dst,
        total_recv=cu_recv_list[-1],
        T_local=T_local,
        num_tiles=len(tile_seg),
        tile_seg=_i32(tile_seg),
        tile_off=_i32(tile_off),
        seg_src=_i32(seg_src),
        seg_dst=_i32(seg_dst),
        seg_len=_i32(seg_len),
        seg_sl=_i32(seg_sl),
        cu_recv=_i32(cu_recv_list),
    )


def get_lm_attn_balance_plan(packed_seq_params, T_local: int, device: torch.device, group=None):
    cached = getattr(packed_seq_params, "_lm_attn_balance_plan", "UNSET")
    if cached != "UNSET":
        return cached
    if group is None:
        group = _get_lm_attn_group()
    if group is None:
        packed_seq_params._lm_attn_balance_plan = None
        return None
    world = dist.get_world_size(group)
    my_rank = dist.get_rank(group)
    if world <= 1:
        packed_seq_params._lm_attn_balance_plan = None
        return None

    cu_cpu = getattr(packed_seq_params, "cu_seqlens_cpu", None)
    if cu_cpu is None:
        cu_cpu = packed_seq_params.cu_seqlens_q.cpu()
    cu_list = cu_cpu.tolist()
    starts = []
    seqlens = []
    for i in range(len(cu_list) - 1):
        ln = int(cu_list[i + 1]) - int(cu_list[i])
        if ln > 0:
            starts.append(int(cu_list[i]))
            seqlens.append(ln)

    from aiak_training_llm.utils.host_groups import gloo_like
    every = [None] * world
    dist.all_gather_object(every, (seqlens, starts), group=gloo_like(group, "lm_attn_balance"))
    all_seqlens = [e[0] for e in every]
    all_starts = [e[1] for e in every]

    plan = _build_plan_from_seqlens(all_seqlens, all_starts, my_rank, T_local, device, group)
    packed_seq_params._lm_attn_balance_plan = plan
    return plan


def _pack_qkv(q, k, v, plan: _LmAttnBalancePlan):
    buf = torch.empty((plan.total_send, 4, 256), device=q.device, dtype=torch.bfloat16)
    if plan.num_tiles > 0:
        _pack_qkv_kernel[(plan.num_tiles,)](
            q, k, v, buf,
            plan.tile_seg, plan.tile_off,
            plan.seg_src, plan.seg_dst, plan.seg_len, plan.seg_sl,
            plan.num_tiles, TILE_R=_TILE_R, num_warps=4,
        )
    return buf


def _unpack_o(send_o, T_local: int, plan: _LmAttnBalancePlan):
    o = torch.zeros((T_local, 16, 256), device=send_o.device, dtype=torch.bfloat16)
    if plan.num_tiles > 0:
        _unpack_o_kernel[(plan.num_tiles,)](
            send_o, o,
            plan.tile_seg, plan.tile_off,
            plan.seg_src, plan.seg_dst, plan.seg_len, plan.seg_sl,
            plan.num_tiles, TILE_R=_TILE_R, num_warps=4,
        )
    return o


def _pack_qkvdo(q, k, v, do, plan: _LmAttnBalancePlan):
    buf = torch.empty((plan.total_send, 6, 256), device=q.device, dtype=torch.bfloat16)
    if plan.num_tiles > 0:
        _pack_qkvdo_kernel[(plan.num_tiles,)](
            q, k, v, do, buf,
            plan.tile_seg, plan.tile_off,
            plan.seg_src, plan.seg_dst, plan.seg_len, plan.seg_sl,
            plan.num_tiles, TILE_R=_TILE_R, num_warps=4,
        )
    return buf


def _unpack_dqdkdv(send_grads, T_local: int, plan: _LmAttnBalancePlan):
    dq = torch.zeros((T_local, 16, 256), device=send_grads.device, dtype=torch.bfloat16)
    dk_p = torch.zeros((4, T_local, 2, 256), device=send_grads.device, dtype=torch.float32)
    dv_p = torch.zeros((4, T_local, 2, 256), device=send_grads.device, dtype=torch.float32)
    if plan.num_tiles > 0:
        send_f32 = send_grads.view(torch.float32)
        _unpack_dqdkdv_kernel[(plan.num_tiles,)](
            send_grads, send_f32, dq, dk_p, dv_p,
            plan.tile_seg, plan.tile_off,
            plan.seg_src, plan.seg_dst, plan.seg_len, plan.seg_sl,
            plan.num_tiles, T_local, TILE_R=_TILE_R, num_warps=4,
        )
    dk = dk_p.sum(dim=0).to(torch.bfloat16)
    dv = dv_p.sum(dim=0).to(torch.bfloat16)
    return dq, dk, dv


def _split_qkv(buf):
    N = buf.shape[0]
    q = torch.empty((N, 2, 256), device=buf.device, dtype=torch.bfloat16)
    k = torch.empty((N, 1, 256), device=buf.device, dtype=torch.bfloat16)
    v = torch.empty((N, 1, 256), device=buf.device, dtype=torch.bfloat16)
    if N > 0:
        _split_qkv_kernel[(triton.cdiv(N, _TILE_R),)](
            buf, q, k, v, N, TILE_R=_TILE_R, num_warps=4,
        )
    return q, k, v


def _split_qkvdo(buf):
    N = buf.shape[0]
    q = torch.empty((N, 2, 256), device=buf.device, dtype=torch.bfloat16)
    k = torch.empty((N, 1, 256), device=buf.device, dtype=torch.bfloat16)
    v = torch.empty((N, 1, 256), device=buf.device, dtype=torch.bfloat16)
    do = torch.empty((N, 2, 256), device=buf.device, dtype=torch.bfloat16)
    if N > 0:
        _split_qkvdo_kernel[(triton.cdiv(N, _TILE_R),)](
            buf, q, k, v, do, N, TILE_R=_TILE_R, num_warps=4,
        )
    return q, k, v, do


def _merge_dqdkdv(dq, dk_f32, dv_f32):
    N = dq.shape[0]
    buf = torch.empty((N, 6, 256), device=dq.device, dtype=torch.bfloat16)
    if N > 0:
        buf_f32 = buf.view(torch.float32)
        _merge_dqdkdv_kernel[(triton.cdiv(N, _TILE_R),)](
            dq, dk_f32, dv_f32, buf, buf_f32, N, TILE_R=_TILE_R, num_warps=4,
        )
    return buf


def balanced_lm_attn_fwd_raw(q, k, v, plan: _LmAttnBalancePlan, scale: float):
    """Forward pass without autograd (for checkpoint forward caching)."""
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    send_qkv = _pack_qkv(q_c, k_c, v_c, plan)
    recv_qkv = torch.empty((plan.total_recv, 4, 256), device=q.device, dtype=torch.bfloat16)
    dist.all_to_all_single(recv_qkv, send_qkv, plan.recv_splits, plan.send_splits, group=plan.group)
    del send_qkv
    q_r, k_r, v_r = _split_qkv(recv_qkv)
    del recv_qkv
    o_r, lse_r, cu_r = _fwd_tma_varlen_raw(q_r, k_r, v_r, plan.cu_recv, scale)
    del q_r, k_r, v_r
    send_o = torch.empty((plan.total_send, 2, 256), device=q.device, dtype=torch.bfloat16)
    dist.all_to_all_single(send_o, o_r, plan.send_splits, plan.recv_splits, group=plan.group)
    o_local = _unpack_o(send_o, q.shape[0], plan)
    return o_local, o_r, lse_r, cu_r


def _balanced_bwd_impl(q_c, k_c, v_c, o_r, lse_r, cu_r, do_c, plan: _LmAttnBalancePlan, scale: float):
    send_qkvd = _pack_qkvdo(q_c, k_c, v_c, do_c, plan)
    recv_qkvd = torch.empty((plan.total_recv, 6, 256), device=q_c.device, dtype=torch.bfloat16)
    dist.all_to_all_single(recv_qkvd, send_qkvd, plan.recv_splits, plan.send_splits, group=plan.group)
    del send_qkvd
    q_r, k_r, v_r, do_r = _split_qkvdo(recv_qkvd)
    del recv_qkvd
    dq_r, dk_r_f32, dv_r_f32 = _bwd_tma_varlen_raw(q_r, k_r, v_r, o_r, lse_r, cu_r, do_r, scale, kv_fp32=True)
    del q_r, k_r, v_r, do_r
    recv_grads = _merge_dqdkdv(dq_r, dk_r_f32, dv_r_f32)
    del dq_r, dk_r_f32, dv_r_f32
    send_grads = torch.empty((plan.total_send, 6, 256), device=q_c.device, dtype=torch.bfloat16)
    dist.all_to_all_single(send_grads, recv_grads, plan.send_splits, plan.recv_splits, group=plan.group)
    del recv_grads
    return _unpack_dqdkdv(send_grads, q_c.shape[0], plan)


class _BalancedLmAttnCachedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, o_r, lse_r, cu_r, plan, scale):
        send_o = torch.empty((plan.total_send, 2, 256), device=q.device, dtype=torch.bfloat16)
        dist.all_to_all_single(send_o, o_r, plan.send_splits, plan.recv_splits, group=plan.group)
        o_local = _unpack_o(send_o, q.shape[0], plan)
        ctx.save_for_backward(q.contiguous(), k.contiguous(), v.contiguous(), o_r, lse_r, cu_r)
        ctx.plan = plan
        ctx.scale = scale
        return o_local

    @staticmethod
    def backward(ctx, do_local):
        q_c, k_c, v_c, o_r, lse_r, cu_r = ctx.saved_tensors
        dq, dk, dv = _balanced_bwd_impl(
            q_c, k_c, v_c, o_r, lse_r, cu_r, do_local.contiguous(), ctx.plan, ctx.scale,
        )
        return dq, dk, dv, None, None, None, None, None


class _BalancedLmAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, plan, scale):
        o_local, o_r, lse_r, cu_r = balanced_lm_attn_fwd_raw(q, k, v, plan, scale)
        ctx.save_for_backward(q.contiguous(), k.contiguous(), v.contiguous(), o_r, lse_r, cu_r)
        ctx.plan = plan
        ctx.scale = scale
        return o_local

    @staticmethod
    def backward(ctx, do_local):
        q_c, k_c, v_c, o_r, lse_r, cu_r = ctx.saved_tensors
        dq, dk, dv = _balanced_bwd_impl(
            q_c, k_c, v_c, o_r, lse_r, cu_r, do_local.contiguous(), ctx.plan, ctx.scale,
        )
        return dq, dk, dv, None, None
