"""Opt-in LLaVA-OneVision-2.5 argument-level performance switches (OV_2_5_OPT_*).

Separated from the OV2.0 OV2_OPT_* switches in opt_switches.py so existing OV2.0
presets and code paths stay completely unchanged.

apply_arg_switches() maps environment switches onto freshly parsed arguments
before validation, touching only performance/housekeeping options (memory
housekeeping, GC, logging cadence, recomputation, fusion, communication overlap,
vision DP balance, MoE permute fusion). Every switch is off unless its
environment variable is set; with none set the arguments are identical to the
command line's. See docs/faster_training_ov25.md.
"""
import os


def _env(name):
    v = os.environ.get(name)
    return None if v in (None, "") else v


def flag(name, default="0"):
    """True when the environment variable OV_2_5_OPT_<name> is set to 1."""
    return os.environ.get(f"OV_2_5_OPT_{name}", default) == "1"


def apply_arg_switches(args):
    """Apply OV_2_5_OPT_* switches to freshly parsed arguments (before validation)."""
    if _env("OV_2_5_OPT_EMPTY_CACHE_LEVEL") is not None:
        args.empty_unused_memory_level = int(_env("OV_2_5_OPT_EMPTY_CACHE_LEVEL"))
    if _env("OV_2_5_OPT_MANUAL_GC") is not None:
        args.manual_gc = True
        args.manual_gc_interval = int(_env("OV_2_5_OPT_MANUAL_GC"))
    if _env("OV_2_5_OPT_LOG_INTERVAL") is not None:
        args.log_interval = int(_env("OV_2_5_OPT_LOG_INTERVAL"))
        args.tensorboard_log_interval = int(_env("OV_2_5_OPT_LOG_INTERVAL"))
        args.log_detail = False
    if _env("OV_2_5_OPT_NO_NAN_CHECK") == "1":
        args.check_for_nan_in_loss_and_grad = False
    if _env("OV_2_5_OPT_NO_BDA_FUSION") == "1":
        args.bias_dropout_fusion = False
    if _env("OV_2_5_OPT_OVERLAP_GRAD") == "1":
        args.overlap_grad_reduce = True
        args.overlap_param_gather = True
    if _env("OV_2_5_OPT_DDP_BUCKET") is not None:
        args.ddp_bucket_size = int(_env("OV_2_5_OPT_DDP_BUCKET"))
    if _env("OV_2_5_OPT_VISION_BALANCE") is not None:
        args.vision_dp_balance = _env("OV_2_5_OPT_VISION_BALANCE") == "1"
    if _env("OV_2_5_OPT_MOE_PERMUTE_FUSION") == "1":
        args.moe_permute_fusion = True
    rec = _env("OV_2_5_OPT_RECOMPUTE")
    if rec is not None:
        if rec == "none":
            args.recompute_granularity = None
            args.recompute_method = None
            args.recompute_num_layers = None
        elif rec == "selective":
            args.recompute_granularity = "selective"
            args.recompute_method = None
            args.recompute_num_layers = None
        elif rec.startswith("block:"):
            args.recompute_granularity = "full"
            args.recompute_method = "block"
            args.recompute_num_layers = int(rec.split(":", 1)[1])
    return args
