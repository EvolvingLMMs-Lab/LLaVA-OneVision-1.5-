import torch
from megatron.core.extensions.transformer_engine import (
    TEDotProductAttention,
    TEColumnParallelLinear,
    TELayerNormColumnParallelLinear,
    TELinear,
    TERowParallelLinear,
)
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules

from aiak_training_llm.models.custom.common.local_norm import LocalNorm
from aiak_training_llm.models.llava_onevision2.adapter import AdapterSubmodules, get_adapter_type
from aiak_training_llm.models.llava_onevision2 import fused_vit_rope_bf16 as _fused_vit_rope_bf16
from aiak_training_llm.models.llava_onevision2 import vit_local_tp
from aiak_training_llm.utils import opt_switches
from aiak_training_llm.models.llava_onevision1_5.llava_onevision1_5_layer_spec import (
    get_qwen_layer_with_te_spec,
)


def get_adapeter_layer_with_spec() -> AdapterSubmodules:
    """Use ADAPTER_TYPE to select local or tensor-parallel adapter linears."""
    adapter_type = get_adapter_type()
    if adapter_type == "TP_LINEAR":
        linear_fc1 = TEColumnParallelLinear
        linear_fc2 = TERowParallelLinear
    elif adapter_type == "LINEAR":
        linear_fc1 = TELinear
        linear_fc2 = TELinear

    return AdapterSubmodules(
        layernorm=LocalNorm,
        linear_fc1=linear_fc1,
        linear_fc2=linear_fc2,
    )


def rotate_half(x):
    """
    Perform interleaved rotation for rotary position embedding.

    Rotates half of the dimensions in an interleaved pattern to match the source model's implementation.
    Transforms (x1, x2, x3, x4) -> (-x2, x1, -x4, x3).

    Args:
        x (torch.Tensor): Input tensor to rotate.

    Returns:
        torch.Tensor: Rotated tensor with the same shape as input.
    """
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1).flatten(-2)


# Cos/sin cache for ViT RoPE. The freqs tensor is the same Python object across
# all 24 ViT layers and both forward/backward calls within a single encoder
# step, so a cache hit skips ~96 redundant cos/sin/repeat computations per
# step. Keyed by (data_ptr, shape, cu_seqlens, t.dtype) to be robust against
# pointer reuse after free; bounded to one entry by clearing before insert so
# no encoder-side cleanup is required.
_ROPE_CACHE = {}


def apply_rotary_pos_emb_vision(t, freqs, config, cu_seqlens=None, rotary_interleaved=False):
    """
    Apply rotary position embedding to vision tokens.

    Args:
        t (torch.Tensor): Input tensor to apply rotary embedding.
        freqs (torch. Tensor): Frequency tensor for rotary embedding.
        config:  Model configuration.
        cu_seqlens (torch.Tensor, optional): Cumulative sequence lengths for packed sequences.
        rotary_interleaved (bool, optional): Whether to use interleaved rotation pattern.

    Returns:
        torch.Tensor: Tensor with rotary position embedding applied.
    """
    if opt_switches.flag("FUSED_VISION_ROPE"):
        from aiak_training_llm.models.llava_onevision2 import fused_vision_rope

        if fused_vision_rope.supported(t, freqs, cu_seqlens):
            return fused_vision_rope.fused_apply_rotary_pos_emb_vision(t, freqs)
    key = (freqs.data_ptr(), tuple(freqs.shape), cu_seqlens is not None, t.dtype)
    cs = _ROPE_CACHE.get(key)
    if cs is None:
        f = freqs.squeeze(1) if cu_seqlens is not None else freqs
        rep = (1, 1, 2) if cu_seqlens is not None else (1, 1, 1, 2)
        # bf16 cache (1b9d69b version, parity 3.1e-2 vs uncached fp32 path).
        # Saved: t.float()/t.to(orig_dtype) round-trip per call.
        cos_ = f.cos().to(t.dtype).repeat(*rep)
        sin_ = f.sin().to(t.dtype).repeat(*rep)
        _ROPE_CACHE.clear()
        _ROPE_CACHE[key] = (cos_, sin_)
        cs = (cos_, sin_)
    cos_, sin_ = cs
    if _fused_vit_rope_bf16.ENABLED and _fused_vit_rope_bf16.usable(t, cos_, sin_):
        return _fused_vit_rope_bf16.fused_vision_rope(t, cos_, sin_)
    return (t * cos_) + (rotate_half(t) * sin_)


_VIT_CUDNN_ATTN = __import__("os").environ.get("OV_2_5_OPT_VIT_CUDNN_ATTN") == "1"
_TE_ATTN_ENV = ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN")


class VitCudnnTEDotProductAttention(TEDotProductAttention):
    """OV_2_5_OPT_VIT_CUDNN_ATTN=1: run the ViT's packed (THD, no mask, head_dim=64) attention on Transformer Engine's
    FusedAttention (cuDNN) backend instead of flash-attn 2 while keeping the LM's attention backend untouched."""

    def forward(self, *args, **kwargs):
        import os
        from transformer_engine.pytorch.attention.dot_product_attention import dot_product_attention as _dpa
        saved = {k: os.environ.get(k) for k in _TE_ATTN_ENV}
        try:
            os.environ.update(NVTE_FLASH_ATTN="0", NVTE_FUSED_ATTN="1", NVTE_UNFUSED_ATTN="0")
            _dpa._attention_backends["backend_selection_requires_update"] = True
            try:
                return super().forward(*args, **kwargs)
            except ValueError as e:
                if "No dot product attention backend" not in str(e):
                    raise
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
                _dpa._attention_backends["backend_selection_requires_update"] = True
                return super().forward(*args, **kwargs)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            _dpa._attention_backends["backend_selection_requires_update"] = True


def get_vision_layer_with_spec() -> ModuleSpec:
    """Use this spec for an implementation using transformer, local or multi-accel engine."""
    _local_tp = vit_local_tp.is_enabled()
    _attn_cls = vit_local_tp.LocalTPVisionSelfAttention if _local_tp else SelfAttention
    _col_cls = vit_local_tp.LocalTPLayerNormColLinear if _local_tp else TELayerNormColumnParallelLinear
    _row_cls = vit_local_tp.LocalTPRowLinear if _local_tp else TERowParallelLinear
    _core_attn_cls = TEDotProductAttention
    if __import__("os").environ.get("OV_2_5_OPT_VIT_TRITON_ATTN") == "1":
        from .vit_triton_attn_d64 import make_vit_triton_d64_attention_class
        _core_attn_cls = make_vit_triton_d64_attention_class()
    elif _VIT_CUDNN_ATTN:
        _core_attn_cls = VitCudnnTEDotProductAttention
    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            self_attention=ModuleSpec(
                module=_attn_cls,
                params={"attn_mask_type": AttnMaskType.no_mask},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=_col_cls,
                    core_attention=_core_attn_cls,
                    linear_proj=_row_cls,
                    apply_rotary_fn=apply_rotary_pos_emb_vision,
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            mlp=ModuleSpec(
                module=MLP,
                submodules=MLPSubmodules(
                    linear_fc1=_col_cls,
                    linear_fc2=_row_cls,
                ),
            ),
            mlp_bda=get_bias_dropout_add,
        ),
    )
