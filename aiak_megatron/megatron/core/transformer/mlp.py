# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
"""mlp module"""

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

from megatron.core.dist_checkpointing import ShardedTensor
from megatron.core.dist_checkpointing.mapping import (
    ReplicaId,
    ShardedStateDict,
    ShardedTensorFactory,
)
from megatron.core.fusions.fused_bias_geglu import bias_geglu_impl
from megatron.core.fusions.fused_bias_gelu import bias_gelu_impl
from megatron.core.fusions.fused_bias_swiglu import bias_swiglu_impl
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.tensor_parallel.random import RecomputeManager


# pylint: disable=missing-class-docstring
@dataclass
class MLPSubmodules:
    linear_fc1: Union[ModuleSpec, type] = None
    linear_fc2: Union[ModuleSpec, type] = None
    bias_activation_func_impl: Union[ModuleSpec, type] = None


class ActivationFuncModule(MegatronModule):
    """ActivationFuncModule"""

    def __init__(self, config, submodules):
        """__init__"""
        super().__init__(config=config)

        self.activation_func = config.activation_func
        self.bias_activation_fusion = config.bias_activation_fusion
        self.activation_func_fp8_input_store = config.activation_func_fp8_input_store
        self.fused_activation_type = "gelu"

        if self.bias_activation_fusion:
            if self.activation_func == F.gelu:
                if config.gated_linear_unit:
                    self.bias_activation_func_impl = bias_geglu_impl
                    self.fused_activation_type = "geglu"
                else:
                    assert config.add_bias_linear is True
                    self.bias_activation_func_impl = bias_gelu_impl
            elif self.activation_func == F.silu and config.gated_linear_unit:
                self.bias_activation_func_impl = bias_swiglu_impl
                self.fused_activation_type = "swiglu"
            else:
                raise ValueError("Only support fusion of gelu and swiglu")
        else:
            if config.gated_linear_unit:
                def glu(x):
                    x = torch.chunk(x, 2, dim=-1)
                    return self.activation_func(x[0]) * x[1]
                self.bias_activation_func_impl = glu
            else:
                self.bias_activation_func_impl = self.activation_func

        if submodules.bias_activation_func_impl is not None:
            self.bias_activation_func_impl = \
                    build_module(submodules.bias_activation_func_impl[self.fused_activation_type])

    def forward(self, intermediate, bias):
        """Applies the activation function to the incoming data."""
        if self.bias_activation_fusion:
            if self.activation_func == F.gelu:
                intermediate = self.bias_activation_func_impl(intermediate, bias)
            elif self.activation_func == F.silu:
                intermediate = self.bias_activation_func_impl(
                    intermediate,
                    bias,
                    self.activation_func_fp8_input_store,
                )
        else:
            if (
                bias is not None
                and self.bias_activation_func_impl is F.gelu
                and __import__("os").environ.get("OV_2_5_OPT_VIT_FUSED_BIAS_GELU") == "1"
            ):
                from aiak_training_llm.models.llava_onevision2.vit_fused_bias_gelu import fused_bias_gelu_exact
                return fused_bias_gelu_exact(intermediate, bias)
            if bias is not None:
                intermediate = intermediate + bias
            intermediate = self.bias_activation_func_impl(intermediate)
        return intermediate


class MLP(MegatronModule):
    """
    MLP will take the input with h hidden state, project it to 4*h
    hidden dimension, perform nonlinear transformation, and project the
    state back into h hidden dimension.


    Returns an output and a bias to be added to the output.
    If config.add_bias_linear is False, the bias returned is None.

    We use the following notation:
     h: hidden size
     p: number of tensor model parallel partitions
     b: batch size
     s: sequence length
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: MLPSubmodules,
        is_expert: bool = False,
        input_size: int = None,
    ):
        super().__init__(config=config)

        self.config: TransformerConfig = config

        self.input_size = input_size if input_size is not None else self.config.hidden_size

        # If this is a gated linear unit we double the output width, see https://arxiv.org/pdf/2002.05202.pdf
        ffn_hidden_size = self.config.ffn_hidden_size
        if self.config.gated_linear_unit:
            ffn_hidden_size *= 2

        self.linear_fc1 = build_module(
            submodules.linear_fc1,
            self.input_size,
            ffn_hidden_size,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=self.config.add_bias_linear,
            skip_bias_add=True,
            is_expert=is_expert,
            tp_comm_buffer_name='fc1',
        )

        self.activation_func = ActivationFuncModule(self.config, submodules)

        self.linear_fc2 = build_module(
            submodules.linear_fc2,
            self.config.ffn_hidden_size,
            self.config.hidden_size,
            config=self.config,
            init_method=self.config.output_layer_init_method,
            bias=self.config.add_bias_linear,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=is_expert,
            tp_comm_buffer_name='fc2',
        )

    def activation_func_recompute_forward(self, hidden_states):
        """activation_func_recompute forward """
        #print ("activation_func_recompute_forward step1")
        # [s, b, 4 * h/p]
        intermediate_parallel, bias_parallel = self.linear_fc1(hidden_states)

        # activation function
        self.recompute_manager = RecomputeManager()
        intermediate_parallel = self.recompute_manager.checkpoint(self.activation_func,
                                                                  False,
                                                                  intermediate_parallel,
                                                                  bias_parallel)
        # [s, b, h]
        output, output_bias = self.linear_fc2(intermediate_parallel)
        self.recompute_manager.discard_output()
        if output.requires_grad:
            output.register_hook(self.recompute_manager.recompute)

        return output, output_bias

    def forward(self, hidden_states):
        """ forward """
        if self.config.dense_mlp_activation_func_recompute:
            return self.activation_func_recompute_forward(hidden_states)

        # [s, b, 4 * h/p]
        intermediate_parallel, bias_parallel = self.linear_fc1(hidden_states)

        # activation function
        intermediate_parallel = self.activation_func(intermediate_parallel, bias_parallel)

        # [s, b, h]
        output, output_bias = self.linear_fc2(intermediate_parallel)

        return output, output_bias

    # pylint: disable=missing-function-docstring
    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """sharded state dict"""
        sharded_state_dict = {}
        for name, module in self._modules.items():
            sub_sd = module.sharded_state_dict(f'{prefix}{name}.', sharded_offsets, metadata)
            if self.config.gated_linear_unit and name == 'linear_fc1':
                # NOTE: In custom FSDP, we can have no weight in local.
                if not self.config.use_custom_fsdp:
                    assert f'{prefix}{name}.weight' in sub_sd, sub_sd.keys()
                for k, v in sub_sd.items():
                    if k in (f'{prefix}{name}.weight', f'{prefix}{name}.bias'):
                        sub_sd[k] = apply_swiglu_sharded_factory(v, sharded_offsets)
            sharded_state_dict.update(sub_sd)
        return sharded_state_dict

    def backward_dw(self):
        try:
            self.linear_fc2.backward_dw()
            self.linear_fc1.backward_dw()
        except Exception as e:
            raise RuntimeError(f"MLP backward_dw execution failed: {str(e)}") from e


# pylint: disable=missing-function-docstring
def apply_swiglu_sharded_factory(original_sh_ten, sharded_offsets):
    # We must split the tensor into 2 parts, each sharded separately.
    # This requires a ShardedTensorFactory which `chunk`s during saving
    # and `cat`s during loading

    swiglu_shard_axis = 0
    prepend_axis_num = len(sharded_offsets)
    original_shape = original_sh_ten.local_shape
    original_numel = int(np.prod(original_shape))
    local_axis_size = original_shape[swiglu_shard_axis]
    assert (
        original_sh_ten.global_offset[swiglu_shard_axis + prepend_axis_num] % local_axis_size == 0
    )
    rank_offset = (
        original_sh_ten.global_offset[swiglu_shard_axis + prepend_axis_num] // local_axis_size
    )
    axis_frag = original_sh_ten.axis_fragmentations[swiglu_shard_axis + prepend_axis_num]

    @torch.no_grad()
    def sh_ten_build_fn(
        key: str, t: torch.Tensor, replica_id: ReplicaId, flattened_range: Optional[slice]
    ):
        offset_w = (swiglu_shard_axis + prepend_axis_num, rank_offset, axis_frag * 2)
        offset_v = (swiglu_shard_axis + prepend_axis_num, rank_offset + axis_frag, axis_frag * 2)
        if flattened_range is None:
            tensor_w, tensor_v = torch.chunk(t, 2, dim=swiglu_shard_axis)
            return [
                ShardedTensor.from_rank_offsets(
                    key,
                    tensor_w,
                    *sharded_offsets,
                    offset_w,
                    replica_id=replica_id,
                    prepend_axis_num=prepend_axis_num,
                ),
                ShardedTensor.from_rank_offsets(
                    key,
                    tensor_v,
                    *sharded_offsets,
                    offset_v,
                    replica_id=replica_id,
                    prepend_axis_num=prepend_axis_num,
                ),
            ]
        else:
            # Here we need to map a slice `t` (`flattened_range` specifies slice start and stop)
            # of the *original* flattened tensor into slices `w` and `v` of chunked
            # and flattened tensor.
            # Example:
            # If original tensor has (16, 5) shape and flattened_range is `slice(8, 64)`,
            # then `t` has shape `(56,)` and we need to create 2 tensors:
            # w: first 32 elements of `t` with flattened_range slice(8, 40)
            # v: last 24 elements of `t` with flattened_range slice(0, 24)
            # Global offsets are the same as in the non-flattened case
            assert t.ndim == 1, (key, t.shape)
            non_flat_local_shape = (original_shape[0] // 2, *original_shape[1:])
            chunk_numel = original_numel // 2
            result = []
            if flattened_range.start < chunk_numel:
                # Non-empty `w` chunk
                tensor_w = t[: chunk_numel - flattened_range.start]
                flattened_range_w = slice(
                    flattened_range.start, min(chunk_numel, flattened_range.stop)
                )
                assert len(tensor_w) == flattened_range_w.stop - flattened_range_w.start
                result.append(
                    ShardedTensor.from_rank_offsets_flat(
                        key,
                        tensor_w,
                        non_flat_local_shape,
                        *sharded_offsets,
                        offset_w,
                        replica_id=replica_id,
                        prepend_axis_num=prepend_axis_num,
                        flattened_range=flattened_range_w,
                    )
                )
            if flattened_range.stop > chunk_numel:
                # Non-empty `v` chunk
                tensor_v = t[-(flattened_range.stop - chunk_numel) :]
                flattened_range_v = slice(
                    max(chunk_numel, flattened_range.start) - chunk_numel,
                    flattened_range.stop - chunk_numel,
                )
                assert len(tensor_v) == flattened_range_v.stop - flattened_range_v.start, (
                    len(tensor_v),
                    flattened_range_v,
                )

                result.append(
                    ShardedTensor.from_rank_offsets_flat(
                        key,
                        tensor_v,
                        non_flat_local_shape,
                        *sharded_offsets,
                        offset_v,
                        replica_id=replica_id,
                        prepend_axis_num=prepend_axis_num,
                        flattened_range=flattened_range_v,
                    )
                )
            assert sum(sh_ten.data.numel() for sh_ten in result) == t.numel(), (result, t.shape)
            return result

    def sh_ten_merge_fn(sub_state_dict):
        with torch.no_grad():
            return torch.cat(sub_state_dict)

    return ShardedTensorFactory(
        original_sh_ten.key,
        original_sh_ten.data,
        sh_ten_build_fn,
        sh_ten_merge_fn,
        original_sh_ten.replica_id,
        flattened_range=original_sh_ten.flattened_range,
    )
