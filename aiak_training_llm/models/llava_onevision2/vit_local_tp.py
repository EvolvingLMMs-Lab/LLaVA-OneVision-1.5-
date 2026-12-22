"""Hybrid Local-TP / TP4-no-SP ViT execution (OV_2_5_OPT_VIT_LOCAL_TP=1).

Motivation
----------
Under TP=4 + sequence_parallel + VISION_CHUNK_PATCHES=2500, packed video bins can have
100-250 vision chunks per micro-batch x 24 ViT layers = 2,400-6,000 layer instances per
micro-batch. With sequence parallelism enabled on the 303M-param ViT, each layer executes
14 tiny TP collectives (fwd + recompute + bwd), totaling ~85,000 NCCL calls per 3 iters
(~25.7 s GPU time + >20 s CPU launch gaps and TP-rank skew).

Design
------
All ViT nn.Parameters keep their exact TP4-sharded checkpoint/canonical/optimizer layout
unchanged, with `vision_config.sequence_parallel = False` so every hooked ViT module
(patch_embed, vit_layer0, adapter) consistently observes full-sequence inputs (scale=1).

Per vision chunk (wrapped in outer per-chunk activation checkpointing):
  - Normal chunks (n_patches <= OV_2_5_OPT_VIT_LOCAL_TP_MAX_PATCHES, default 2600):
    Run in LOCAL-TP mode using weights gathered once per micro-batch (~604 MB bf16 in
    1 flat dist.all_gather_into_tensor): all 16 heads + 4096 FFN run locally with ZERO
    NCCL calls and NO inner per-layer recomputation (~1.5 GiB peak per chunk).
    Backward computes dX = dY @ W_full locally and slices only this TP rank's shard for
    dW_shard / db_shard (4x less wgrad FLOPs, ZERO backward NCCL).
  - Oversized chunks (n_patches > 2600, e.g. giant single images or unsplit multi-frame
    videos): automatically run in TP4 no-SP mode (4 heads, 1024 FFN, 1/4x compute,
    1/4x active-layer memory, inner per-layer full recompute, only 2 AllReduces/layer).
    This avoids both the 4x compute regression on giant chunks and the 4x memory spike.
"""

from contextlib import contextmanager
from copy import deepcopy
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core import parallel_state
from megatron.core.extensions.transformer_engine import (
    TELayerNormColumnParallelLinear,
    TERowParallelLinear,
)
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.spec_utils import build_module

ENABLED = os.environ.get("OV_2_5_OPT_VIT_LOCAL_TP") == "1"
LOCAL_TP_MAX_PATCHES = int(os.environ.get("OV_2_5_OPT_VIT_LOCAL_TP_MAX_PATCHES", "2600"))
LOCAL_TP_MAX_ATTN_SQ = int(os.environ.get("OV_2_5_OPT_VIT_LOCAL_TP_MAX_ATTN_SQ", "0"))
RECOMPUTE_PATCH_THRESH = int(os.environ.get("OV_2_5_OPT_VIT_LOCAL_TP_RECOMPUTE_THRESH", "4096"))
TP4_RECOMPUTE_PATCH_THRESH = int(os.environ.get("OV_2_5_OPT_VIT_TP4_RECOMPUTE_THRESH", "0"))
FUSE_ROW_BIAS = os.environ.get("OV_2_5_OPT_VIT_FUSE_ROW_BIAS") == "1"
FUSED_QKV_ROPE = os.environ.get("OV_2_5_OPT_VIT_FUSED_QKV_ROPE") == "1"

# Active gathered weight map: id(module) -> (w_full, b_full_or_None)
_ACTIVE_WEIGHTS: Optional[Dict[int, Tuple[torch.Tensor, Optional[torch.Tensor]]]] = None
# Whether the currently executing vision chunk uses local-TP (True) or TP4 no-SP (False)
_IN_LOCAL_TP_CHUNK: bool = False


def is_enabled() -> bool:
    if not ENABLED:
        return False
    if parallel_state.model_parallel_is_initialized():
        return parallel_state.get_tensor_model_parallel_world_size() > 1
    return True


def should_use_local_tp(n_patches: int, grid_thw=None, frame_windows_size: int = 1) -> bool:
    if n_patches > LOCAL_TP_MAX_PATCHES:
        return False
    if LOCAL_TP_MAX_ATTN_SQ > 0 and grid_thw is not None:
        g_h = getattr(grid_thw, "_opt_host", None)
        rows = g_h.tolist() if g_h is not None else grid_thw.tolist()
        attn_sq = 0
        for t, h, w in rows:
            hw = int(h) * int(w)
            t = int(t)
            if frame_windows_size > 0 and t > frame_windows_size:
                n_full = t // frame_windows_size
                rem = t % frame_windows_size
                wf = frame_windows_size * hw
                wr = rem * hw
                attn_sq += n_full * wf * wf + wr * wr
            else:
                n = t * hw
                attn_sq += n * n
        if attn_sq > LOCAL_TP_MAX_ATTN_SQ:
            return False
    return True


def is_local_chunk_active() -> bool:
    return _IN_LOCAL_TP_CHUNK and (_ACTIVE_WEIGHTS is not None)


@contextmanager
def chunk_mode(use_local: bool):
    global _IN_LOCAL_TP_CHUNK
    prev = _IN_LOCAL_TP_CHUNK
    _IN_LOCAL_TP_CHUNK = use_local
    try:
        yield
    finally:
        _IN_LOCAL_TP_CHUNK = prev


def _tp_info():
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    tp_group = parallel_state.get_tensor_model_parallel_group()
    return tp_rank, tp_size, tp_group


def _collect_sharded_specs(vision_model) -> List[Tuple[int, str, torch.Tensor, int]]:
    """Deterministic list of (module_id, kind, param, split_dim) for all TP-sharded ViT tensors."""
    specs = []
    if hasattr(vision_model, "patch_embed") and hasattr(vision_model.patch_embed, "proj"):
        proj = vision_model.patch_embed.proj
        if isinstance(proj, ColumnParallelLinear):
            specs.append((id(proj), "w", proj.weight, 0))
    for layer in vision_model.decoder.layers:
        qkv = layer.self_attention.linear_qkv
        specs.append((id(qkv), "w", qkv.weight, 0))
        if getattr(qkv, "use_bias", False) and getattr(qkv, "bias", None) is not None and qkv.bias.numel() > 0:
            specs.append((id(qkv), "b", qkv.bias, 0))
        proj = layer.self_attention.linear_proj
        specs.append((id(proj), "w", proj.weight, 1))
        fc1 = layer.mlp.linear_fc1
        specs.append((id(fc1), "w", fc1.weight, 0))
        if getattr(fc1, "use_bias", False) and getattr(fc1, "bias", None) is not None and fc1.bias.numel() > 0:
            specs.append((id(fc1), "b", fc1.bias, 0))
        fc2 = layer.mlp.linear_fc2
        specs.append((id(fc2), "w", fc2.weight, 1))
    return specs


def gather_vit_weights(
    vision_model, force: bool = False
) -> Dict[int, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """AllGather all TP-sharded ViT weights in ONE flat NCCL collective."""
    global _ACTIVE_WEIGHTS
    if _ACTIVE_WEIGHTS is not None and not force:
        return _ACTIVE_WEIGHTS
    _, tp_size, tp_group = _tp_info()
    specs = _collect_sharded_specs(vision_model)
    assert specs, "No TP-sharded ViT weights found"
    dtype = specs[0][2].dtype
    device = specs[0][2].device

    with torch.no_grad():
        total_local = sum(p.numel() for _, _, p, _ in specs)
        local_flat = torch.empty((total_local,), dtype=dtype, device=device)
        off = 0
        offsets = []
        for mod_id, kind, p, split_dim in specs:
            n = p.numel()
            local_flat[off : off + n].copy_(p.detach().reshape(-1))
            offsets.append((mod_id, kind, off, n, tuple(p.shape), split_dim))
            off += n

        full_flat = torch.empty((tp_size, total_local), dtype=dtype, device=device)
        dist.all_gather_into_tensor(full_flat, local_flat, group=tp_group)
        del local_flat

        w_map: Dict[int, torch.Tensor] = {}
        b_map: Dict[int, torch.Tensor] = {}
        for mod_id, kind, o, n, shape, split_dim in offsets:
            sl = full_flat[:, o : o + n]  # [tp_size, n]
            if split_dim == 0:
                if len(shape) == 2:
                    t = sl.contiguous().view(tp_size * shape[0], shape[1])
                else:
                    t = sl.contiguous().view(tp_size * shape[0])
            else:
                # shape = (O, I_loc) -> [tp, O, I_loc] -> [O, tp * I_loc]
                t = (
                    sl.reshape(tp_size, shape[0], shape[1])
                    .permute(1, 0, 2)
                    .reshape(shape[0], tp_size * shape[1])
                    .contiguous()
                )
            if kind == "w":
                w_map[mod_id] = t
            else:
                b_map[mod_id] = t
        del full_flat

    out: Dict[int, Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
    for mod_id, w in w_map.items():
        out[mod_id] = (w, b_map.get(mod_id))
    _ACTIVE_WEIGHTS = out
    return out


def release_vit_weights() -> None:
    global _ACTIVE_WEIGHTS
    _ACTIVE_WEIGHTS = None


def has_active_weights() -> bool:
    return _ACTIVE_WEIGHTS is not None


class _LocalColLinearFn(torch.autograd.Function):
    """Forward uses full gathered W/b; backward computes dX via W_full and local-shard dW/db."""

    @staticmethod
    def forward(ctx, x, w_shard, b_shard, w_full, b_full, tp_rank: int):
        out = F.linear(x, w_full, b_full)
        ctx.save_for_backward(x, w_full)
        ctx.o_loc = w_shard.shape[0]
        ctx.tp_rank = tp_rank
        ctx.has_bias = b_shard is not None
        ctx.b_dtype = b_shard.dtype if b_shard is not None else None
        return out

    @staticmethod
    def backward(ctx, dy):
        x, w_full = ctx.saved_tensors
        dx = dy @ w_full if ctx.needs_input_grad[0] else None
        dw_shard = None
        db_shard = None
        if ctx.needs_input_grad[1] or (ctx.has_bias and ctx.needs_input_grad[2]):
            dy_2d = dy.reshape(-1, w_full.shape[0])
            st = ctx.tp_rank * ctx.o_loc
            dy_loc = dy_2d[:, st : st + ctx.o_loc]
            if ctx.needs_input_grad[1]:
                dw_shard = dy_loc.t() @ x.reshape(-1, x.shape[-1])
            if ctx.has_bias and ctx.needs_input_grad[2]:
                if FUSE_ROW_BIAS:
                    db_shard = dy_loc.sum(dim=0, dtype=torch.float32).to(ctx.b_dtype)
                else:
                    db_shard = dy_loc.float().sum(dim=0).to(ctx.b_dtype)
        return dx, dw_shard, db_shard, None, None, None


class _LocalRowLinearFn(torch.autograd.Function):
    """Forward uses full gathered W (and optional fused bias); backward computes dX via W_full and local-shard dW."""

    @staticmethod
    def forward(ctx, x, w_shard, b_full, w_full, tp_rank: int):
        out = F.linear(x, w_full, b_full)
        ctx.save_for_backward(x, w_full)
        ctx.i_loc = w_shard.shape[1]
        ctx.tp_rank = tp_rank
        ctx.has_bias = b_full is not None
        ctx.b_dtype = b_full.dtype if b_full is not None else None
        return out

    @staticmethod
    def backward(ctx, dy):
        x, w_full = ctx.saved_tensors
        dx = dy @ w_full if ctx.needs_input_grad[0] else None
        dw_shard = None
        db = None
        if ctx.needs_input_grad[1] or (ctx.has_bias and ctx.needs_input_grad[2]):
            dy_2d = dy.reshape(-1, dy.shape[-1])
            if ctx.needs_input_grad[1]:
                x_2d = x.reshape(-1, w_full.shape[1])
                st = ctx.tp_rank * ctx.i_loc
                x_loc = x_2d[:, st : st + ctx.i_loc]
                dw_shard = dy_2d.t() @ x_loc
            if ctx.has_bias and ctx.needs_input_grad[2]:
                db = dy_2d.sum(dim=0, dtype=torch.float32).to(ctx.b_dtype)
        return dx, dw_shard, db, None, None


class _BwdGatherGuardFn(torch.autograd.Function):
    """Wraps a checkpointed chunk output: gathers ViT weights lazily on first local-TP chunk backward."""

    @staticmethod
    def forward(ctx, emb, vision_model):
        ctx.vision_model = vision_model
        return emb

    @staticmethod
    def backward(ctx, grad_out):
        if _ACTIVE_WEIGHTS is None:
            gather_vit_weights(ctx.vision_model)
        return grad_out, None


class _BwdReleaseGuardFn(torch.autograd.Function):
    """Wraps a checkpointed chunk input: releases ViT weights when the last local-TP chunk finishes backward."""

    @staticmethod
    def forward(ctx, imgs, bwd_state):
        ctx.bwd_state = bwd_state
        return imgs

    @staticmethod
    def backward(ctx, grad_imgs):
        ctx.bwd_state[0] -= 1
        if ctx.bwd_state[0] <= 0:
            release_vit_weights()
        return grad_imgs, None


def wrap_chunk_checkpoint(
    chunk_fn, images: torch.Tensor, vision_model, bwd_state: List[int], grid_thw=None
) -> torch.Tensor:
    """Outer checkpoint for one vision chunk, selecting Local-TP (small/medium) or TP4-no-SP (giant/high-attn)."""
    from megatron.core import tensor_parallel as _tp

    fws = getattr(vision_model, "frame_windows_size", 1)
    use_local = should_use_local_tp(int(images.shape[0]), grid_thw=grid_thw, frame_windows_size=fws)
    if use_local:
        if _ACTIVE_WEIGHTS is None:
            gather_vit_weights(vision_model)

        def _wrapped(imgs):
            with chunk_mode(True):
                return chunk_fn(imgs)

        bwd_state[0] += 1
        imgs_req = _BwdReleaseGuardFn.apply(images.detach().requires_grad_(True), bwd_state)
        emb = _tp.checkpoint(_wrapped, False, imgs_req)
        return _BwdGatherGuardFn.apply(emb, vision_model)

    def _wrapped_tp4(imgs):
        with chunk_mode(False):
            return chunk_fn(imgs)

    return _tp.checkpoint(_wrapped_tp4, False, images.detach().requires_grad_(True))


class LocalTPPatchProj(ColumnParallelLinear):
    """ColumnParallelLinear for ParallelPatchEmbed.proj: Local-TP on small chunks, TP4 on giant chunks."""

    def forward(self, input_):
        if not is_local_chunk_active() or id(self) not in _ACTIVE_WEIGHTS:
            return super().forward(input_)
        w_full, _ = _ACTIVE_WEIGHTS[id(self)]
        x = input_ if input_.dtype == w_full.dtype else input_.to(w_full.dtype)
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        out = _LocalColLinearFn.apply(x, self.weight, None, w_full, None, tp_rank)
        return out, None


class LocalTPLayerNormColLinear(TELayerNormColumnParallelLinear):
    """TELayerNormColumnParallelLinear: Local-TP (0 NCCL) on small chunks, TP4-no-SP on giant chunks."""

    def forward(self, x):
        if not is_local_chunk_active() or id(self) not in _ACTIVE_WEIGHTS:
            return super().forward(x)
        w_full, b_full = _ACTIVE_WEIGHTS[id(self)]
        x_ln = F.layer_norm(
            x,
            (x.shape[-1],),
            self.layer_norm_weight,
            self.layer_norm_bias,
            self.config.layernorm_epsilon,
        )
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        b_shard = (
            self.bias
            if (getattr(self, "use_bias", False) and getattr(self, "bias", None) is not None and self.bias.numel() > 0)
            else None
        )
        out = _LocalColLinearFn.apply(x_ln, self.weight, b_shard, w_full, b_full, tp_rank)
        return out, None


class LocalTPRowLinear(TERowParallelLinear):
    """TERowParallelLinear: Local-TP (0 NCCL) on small chunks, TP4-no-SP on giant chunks."""

    def forward(self, x):
        if not is_local_chunk_active() or id(self) not in _ACTIVE_WEIGHTS:
            return super().forward(x)
        w_full, _ = _ACTIVE_WEIGHTS[id(self)]
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        has_bias = (
            getattr(self, "use_bias", False)
            and getattr(self, "bias", None) is not None
            and self.bias.numel() > 0
        )
        if FUSE_ROW_BIAS and has_bias:
            out = _LocalRowLinearFn.apply(x, self.weight, self.bias, w_full, tp_rank)
            return out, None
        out = _LocalRowLinearFn.apply(x, self.weight, None, w_full, tp_rank)
        if self.te_return_bias:
            return out, (self.bias if has_bias else None)
        if has_bias:
            out = out + self.bias
        return out, None


class LocalTPVisionSelfAttention(SelfAttention):
    """SelfAttention supporting both Local-TP (all 16 heads) and TP4-no-SP (4 heads)."""

    def __init__(
        self,
        config,
        submodules,
        layer_number: int,
        attn_mask_type=AttnMaskType.padding,
        cp_comm_type: str = None,
    ):
        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            attn_mask_type=attn_mask_type,
            cp_comm_type=cp_comm_type,
        )
        self._tp_core_attention = self.core_attention
        self._tp_num_heads = self.num_attention_heads_per_partition
        self._tp_num_groups = self.num_query_groups_per_partition

        local_cfg = deepcopy(config)
        local_cfg.tensor_model_parallel_size = 1
        local_cfg.sequence_parallel = False
        from megatron.core.extensions import transformer_engine as _mte

        _orig_get_tp = _mte.get_tensor_model_parallel_group
        _mte.get_tensor_model_parallel_group = lambda *a, **kw: None
        try:
            self._local_core_attention = build_module(
                submodules.core_attention,
                config=local_cfg,
                layer_number=self.layer_number,
                attn_mask_type=attn_mask_type,
                attention_type="self",
                cp_comm_type=cp_comm_type,
            )
        finally:
            _mte.get_tensor_model_parallel_group = _orig_get_tp
        self._local_num_heads = config.num_attention_heads
        self._local_num_groups = config.num_query_groups

    def forward(
        self,
        hidden_states,
        attention_mask,
        attn_mask_type=None,
        key_value_states=None,
        inference_params=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        sequence_len_offset=None,
    ):
        if is_local_chunk_active():
            self.core_attention = self._local_core_attention
            self.num_attention_heads_per_partition = self._local_num_heads
            self.num_query_groups_per_partition = self._local_num_groups
        else:
            self.core_attention = self._tp_core_attention
            self.num_attention_heads_per_partition = self._tp_num_heads
            self.num_query_groups_per_partition = self._tp_num_groups

        if (
            FUSED_QKV_ROPE
            and key_value_states is None
            and inference_params is None
            and rotary_pos_emb is not None
            and not self.config.flash_decode
            and packed_seq_params is not None
            and packed_seq_params.qkv_format == "thd"
            and self.q_layernorm is None
            and self.k_layernorm is None
            and self.num_attention_heads_per_partition == self.num_query_groups_per_partition
            and self.hidden_size_per_attention_head == 64
            and hidden_states.dim() == 3
            and hidden_states.shape[1] == 1
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_cuda
        ):
            freqs = rotary_pos_emb[0] if isinstance(rotary_pos_emb, tuple) else rotary_pos_emb
            if not isinstance(rotary_pos_emb, tuple) or rotary_pos_emb[1] is freqs:
                from .llava_onevision2_layer_spec import _ROPE_CACHE
                from .fused_vit_qkv_rope import fused_vit_qkv_rope

                mixed_qkv, _ = self.linear_qkv(hidden_states)
                key_c = (freqs.data_ptr(), tuple(freqs.shape), True, mixed_qkv.dtype)
                cs = _ROPE_CACHE.get(key_c)
                if cs is None:
                    f = freqs.squeeze(1)
                    cos_ = f.cos().to(mixed_qkv.dtype).repeat(1, 1, 2)
                    sin_ = f.sin().to(mixed_qkv.dtype).repeat(1, 1, 2)
                    _ROPE_CACHE.clear()
                    _ROPE_CACHE[key_c] = (cos_, sin_)
                    cs = (cos_, sin_)
                cos_, sin_ = cs
                if cos_.is_contiguous() and sin_.is_contiguous() and tuple(cos_.shape) == (mixed_qkv.shape[0], 1, 64):
                    H = self.num_attention_heads_per_partition
                    query, key, value = fused_vit_qkv_rope(mixed_qkv, cos_, sin_, H, 64)
                    if self.checkpoint_core_attention and self.training:
                        core_attn_out = self._checkpointed_attention_forward(
                            query, key, value, attention_mask,
                            attn_mask_type=attn_mask_type,
                            attention_bias=attention_bias,
                            packed_seq_params=packed_seq_params,
                        )
                    else:
                        core_attn_out = self.core_attention(
                            query, key, value, attention_mask,
                            attn_mask_type=attn_mask_type,
                            attention_bias=attention_bias,
                            packed_seq_params=packed_seq_params,
                        )
                    core_attn_out = core_attn_out.reshape(core_attn_out.size(0), 1, -1)
                    return self.linear_proj(core_attn_out)

        return super().forward(
            hidden_states,
            attention_mask,
            attn_mask_type=attn_mask_type,
            key_value_states=key_value_states,
            inference_params=inference_params,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
        )
