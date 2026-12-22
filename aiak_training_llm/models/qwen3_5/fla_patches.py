"""Stop flash-linear-attention's short kernels from recompiling at data-dependent sequence lengths (OV_2_5_OPT_FLA_FIXED_NB=1).

fla 0.5.1 passes NB = cdiv(T, ...) as a tl.constexpr to causal_conv1d_{fwd,bwd}_kernel, l2norm_{fwd,bwd}_kernel and
layer_norm_gated_{fwd,bwd}_kernel. NB is only part of the autotune key: the kernel bodies never read it, and
triton_autotune caps every autotuner to one configuration chosen without the key. But as a constexpr every new value
compiles a new (identical) binary: whenever a packed bin first reaches a new length bucket, every rank holding such a
bin spends ~1.4 s in Triton compilation inside the training step. Launching with one fixed NB gives the same kernels
and the same results without the recompilations.
"""
_FIXED_NB = 1


class _FixedNB:
    """Stands in for an (autotuned) Triton kernel: kernel[grid](..., NB=...) launches with NB fixed."""

    def __init__(self, kernel):
        self._kernel = kernel

    def __getitem__(self, grid):
        launch = self._kernel[grid]

        def run(*args, **kwargs):
            if "NB" in kwargs:
                kwargs["NB"] = _FIXED_NB
            return launch(*args, **kwargs)

        return run

    def __getattr__(self, name):
        return getattr(self._kernel, name)


def apply():
    import importlib

    targets = {
        "fla.modules.conv.triton.ops": ("causal_conv1d_fwd_kernel", "causal_conv1d_bwd_kernel"),
        "fla.modules.l2norm": ("l2norm_fwd_kernel", "l2norm_bwd_kernel"),
        "fla.modules.fused_norm_gate": ("layer_norm_gated_fwd_kernel", "layer_norm_gated_bwd_kernel"),
    }
    done = []
    for mod_name, names in targets.items():
        mod = importlib.import_module(mod_name)
        for n in names:
            k = getattr(mod, n, None)
            if k is not None and not isinstance(k, _FixedNB):
                setattr(mod, n, _FixedNB(k))
                done.append(f"{mod_name}.{n}")
    return done


def apply_host_sync_free():
    """OV_2_5_OPT_HOST_SYNC_FREE=1: fla's prepare_chunk_indices builds the chunk index table on the host (from
    cu_seqlens_cpu) and copies it with a blocking .to(cu_seqlens); copy it from pinned memory without blocking
    instead (same values, dtype and device). Replaces the function in every loaded fla module that imported it."""
    import sys
    import torch
    from fla.ops.utils import index as idx
    from fla.utils import tensor_cache

    orig = idx.prepare_chunk_indices

    @tensor_cache
    def prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=None):
        src = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
        chunk_counts = (idx.prepare_lens(src) + (chunk_size - 1)).div(chunk_size, rounding_mode="floor")
        seg_id, intra_chunk_idx = idx._segmented_arange(chunk_counts)
        out = torch.stack([seg_id, intra_chunk_idx], 1)
        if out.device.type == "cpu" and cu_seqlens.is_cuda:
            return out.to(cu_seqlens.dtype).pin_memory().to(cu_seqlens.device, non_blocking=True)
        return out.to(cu_seqlens)

    n = 0
    for name, mod in list(sys.modules.items()):
        if name.startswith("fla") and getattr(mod, "prepare_chunk_indices", None) is orig:
            setattr(mod, "prepare_chunk_indices", prepare_chunk_indices)
            n += 1
    return n
