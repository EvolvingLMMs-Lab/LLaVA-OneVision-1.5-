"""Cap Triton autotuning to a single config (fla GDN / l2norm kernels).

Every new packed sequence shape triggers a fresh Triton autotune for the fla kernels.
Autotuning compiles and benchmarks every candidate config (up to ~25 for
``l2norm_bwd_kernel``). When a new shape first shows up mid-run, the GPU is already
nearly full from the backward pass, so loading those candidate binaries fails with
``Triton Error [CUDA]: out of memory`` and kills the run (seen in s3 at iteration 207,
a 25-config sweep of ``l2norm_bwd_kernel``). With packed variable-length data a new
shape can appear at any step, so this is not only a warm-up cost.

The fix is to hook the base ``triton.runtime.autotuner.Autotuner.run`` and reduce the
candidate list to one config before tuning. fla's own autotuner subclass calls
``super().run()``, so this single hook covers ``triton.autotune`` and fla's cached
autotuner. It also works regardless of import order, because it patches the class
rather than kernel instances. The config kept is the first with ``num_warps`` in
4, 8, 2, 16, 1, 32 (in that preference order), else the middle one.

Enabled by default in the training entry point; set ``TRITON_AUTOTUNE_CAP=0`` to
restore full autotuning.
"""

import os
import sys

_TARGET_NUM_WARPS = (4, 8, 2, 16, 1, 32)

# Kernels whose capped config must be a specific one. fla 0.5.1's GDN state recurrence
# (chunk_gated_delta_rule_fwd_kernel_h_blockdim64), compiled by Triton 3.7 for sm_100, is racy for
# num_warps=4 with num_stages=2 (BV 32 and 64) and with num_stages=3, BV 32: the state h differs on
# every call (18-23 % relative L2 error under the default num_warps=4 rule below). Every other
# config is bitwise repeatable and gives the same result; this one is the fastest of them.
_PINNED = {
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64": {"BV": 32, "num_warps": 2, "num_stages": 2},
}

# OV_2_5_OPT_FLA_SM100_TUNED=1: sm100-benchmarked, bitwise-repeatable configs for the remaining
# FLA GDN / conv1d / gated-RMSNorm / l2norm kernels (replacing the generic first-num_warps=4 pick).
# Preserves the default repeatable pin on chunk_gated_delta_rule_fwd_kernel_h_blockdim64.
_PINNED_SM100 = {
    **_PINNED,
    "chunk_gated_delta_rule_fwd_kkt_solve_kernel": {"BK": 64, "num_warps": 1, "num_stages": 3},
    "layer_norm_gated_bwd_kernel": {"BT": 32, "num_warps": 16, "num_stages": 3},
    "layer_norm_gated_fwd_kernel": {"BT": 32, "num_warps": 4, "num_stages": 3},
    "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64": {"BV": 32, "num_warps": 2, "num_stages": 2},
    "chunk_bwd_kernel_dv_local": {"num_warps": 2, "num_stages": 3},
    "causal_conv1d_bwd_kernel": {"BD": 32, "num_warps": 4, "num_stages": 3},
    "causal_conv1d_fwd_kernel": {"BD": 32, "num_warps": 4, "num_stages": 3},
    "prepare_wy_repr_bwd_kernel": {"num_warps": 4, "num_stages": 3},
    "recompute_w_u_fwd_kernel": {"num_warps": 8, "num_stages": 3},
    "l2norm_fwd_kernel": {"BT": 64, "num_warps": 16, "num_stages": 3},
    "l2norm_bwd_kernel": {"BT": 16, "num_warps": 8, "num_stages": 3},
    "chunk_local_cumsum_scalar_kernel": {"num_warps": 1, "num_stages": 3},
}


def _matches(config, want):
    for k, v in want.items():
        got = config.kwargs.get(k) if k in getattr(config, "kwargs", {}) else getattr(config, k, None)
        if got != v:
            return False
    return True


def _pick_one(configs, name=None):
    configs = list(configs)
    if len(configs) <= 1:
        return configs
    table = _PINNED_SM100 if os.environ.get("OV_2_5_OPT_FLA_SM100_TUNED") == "1" else _PINNED
    want = table.get(name)
    if want is not None:
        for c in configs:
            if _matches(c, want):
                return [c]
    for target in _TARGET_NUM_WARPS:
        for c in configs:
            if getattr(c, "num_warps", 4) == target:
                return [c]
    return [configs[len(configs) // 2]]


def apply_triton_autotune_cap() -> bool:
    """Patch Autotuner.run once per process. Returns True if the cap is active."""
    if os.environ.get("TRITON_AUTOTUNE_CAP", "1") == "0":
        return False
    try:
        from triton.runtime.autotuner import Autotuner
    except ImportError:
        return False
    # Same function name as the legacy sitecustomize shim, so the two never stack.
    if getattr(Autotuner.run, "__name__", "") == "_capped_run":
        return True

    orig_run = Autotuner.run

    def _capped_run(self, *args, **kwargs):
        configs = getattr(self, "configs", None)
        if configs is not None and len(configs) > 1:
            self.configs = _pick_one(configs, getattr(getattr(self, "fn", None), "__name__", None))
        return orig_run(self, *args, **kwargs)

    Autotuner.run = _capped_run
    sys.stderr.write("[triton_autotune] Autotuner.run capped to a single config "
                     "(TRITON_AUTOTUNE_CAP=0 to disable)\n")
    return True
