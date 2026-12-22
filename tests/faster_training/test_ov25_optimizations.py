"""CPU-only unit tests for LLaVA-OneVision-2.5 faster-training helpers (OV_2_5_OPT_*)."""
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _load(rel_path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ta = _load("aiak_training_llm/utils/triton_autotune.py", "triton_autotune_ov25_test")
osw25 = _load("aiak_training_llm/utils/opt_switches_ov25.py", "opt_switches_ov25_test")
osw20 = _load("aiak_training_llm/utils/opt_switches.py", "opt_switches_ov20_test")
vb = _load("aiak_training_llm/models/llava_onevision2/vision_balance.py", "vision_balance_ov25_test")


class _FakeConfig:
    def __init__(self, num_warps=4, num_stages=2, **kwargs):
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.kwargs = kwargs


def test_triton_autotune_default_and_sm100_pins(monkeypatch):
    cfgs = [
        _FakeConfig(num_warps=4, num_stages=2, BV=32),
        _FakeConfig(num_warps=2, num_stages=2, BV=32),
        _FakeConfig(num_warps=1, num_stages=3, BK=64),
    ]
    monkeypatch.delenv("OV_2_5_OPT_FLA_SM100_TUNED", raising=False)
    picked = ta._pick_one(cfgs, "chunk_gated_delta_rule_fwd_kernel_h_blockdim64")
    assert len(picked) == 1 and picked[0].num_warps == 2 and picked[0].kwargs["BV"] == 32

    picked_kkt = ta._pick_one(cfgs, "chunk_gated_delta_rule_fwd_kkt_solve_kernel")
    assert len(picked_kkt) == 1 and picked_kkt[0].num_warps == 4

    monkeypatch.setenv("OV_2_5_OPT_FLA_SM100_TUNED", "1")
    picked_kkt_tuned = ta._pick_one(cfgs, "chunk_gated_delta_rule_fwd_kkt_solve_kernel")
    assert len(picked_kkt_tuned) == 1 and picked_kkt_tuned[0].num_warps == 1 and picked_kkt_tuned[0].kwargs["BK"] == 64

    picked_h_tuned = ta._pick_one(cfgs, "chunk_gated_delta_rule_fwd_kernel_h_blockdim64")
    assert len(picked_h_tuned) == 1 and picked_h_tuned[0].num_warps == 2 and picked_h_tuned[0].kwargs["BV"] == 32


def test_opt_switches_ov25_isolated_from_ov20(monkeypatch):
    monkeypatch.setenv("OV_2_5_OPT_VISION_BALANCE", "1")
    monkeypatch.setenv("OV_2_5_OPT_MOE_PERMUTE_FUSION", "1")
    monkeypatch.setenv("OV_2_5_OPT_EMPTY_CACHE_LEVEL", "0")
    monkeypatch.setenv("OV_2_5_OPT_MANUAL_GC", "100")
    monkeypatch.setenv("OV_2_5_OPT_NO_BDA_FUSION", "1")
    monkeypatch.setenv("OV_2_5_OPT_RECOMPUTE", "selective")

    args = types.SimpleNamespace(
        vision_dp_balance=False,
        moe_permute_fusion=False,
        empty_unused_memory_level=1,
        manual_gc=False,
        manual_gc_interval=0,
        bias_dropout_fusion=True,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
    )
    osw25.apply_arg_switches(args)
    assert args.vision_dp_balance is True
    assert args.moe_permute_fusion is True
    assert args.empty_unused_memory_level == 0
    assert args.manual_gc is True and args.manual_gc_interval == 100
    assert args.bias_dropout_fusion is False
    assert args.recompute_granularity == "selective" and args.recompute_method is None

    # OV2.0 opt_switches must ignore OV_2_5_OPT_* variables
    monkeypatch.delenv("OV2_OPT_GC_SYNC", raising=False)
    monkeypatch.delenv("OV2_OPT_NO_RECOMPUTE", raising=False)
    assert osw20.flag("GC_SYNC") is False
    assert osw20.flag("NO_RECOMPUTE") is False


def test_vision_balance_expand_frames_and_quad_lpt():
    grids = [
        torch.tensor([[4, 32, 32]], dtype=torch.int64),
        torch.tensor([[1, 8, 8], [1, 8, 8]], dtype=torch.int64),
        torch.tensor([[1, 8, 8]], dtype=torch.int64),
        torch.empty((0, 3), dtype=torch.int64),
    ]
    expanded = vb._expand_frames(grids, frame_windows_size=1, merge=4)
    assert expanded[0].shape == (4, 3)
    assert all(row == [1, 32, 32] for row in expanded[0].tolist())
    assert expanded[3].shape == (0, 3)

    capped = vb._expand_frames(grids, frame_windows_size=1, merge=4, max_chunk_patches=512)
    assert capped[0].shape == (1, 3)

    unexpanded = vb._expand_frames(grids, frame_windows_size=2, merge=4)
    assert unexpanded[0].shape == (1, 3)

    assign1 = vb.plan_assignment_quad(expanded, frame_windows_size=1)
    assign2 = vb.plan_assignment_quad(expanded, frame_windows_size=1)
    assert assign1 == assign2
    assert sorted(assign1[0]) == [0, 1, 2, 3]


def test_lm_attn_balance_plan_cpu(monkeypatch):
    pytest.importorskip("triton")
    stub = types.ModuleType("aiak_training_llm.models.qwen3_5.fused_lm_attn_d256")
    stub._fwd_tma_varlen_raw = None
    stub._bwd_tma_varlen_raw = None
    for pkg in ("aiak_training_llm", "aiak_training_llm.models", "aiak_training_llm.models.qwen3_5"):
        if pkg not in sys.modules:
            monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
    monkeypatch.setitem(sys.modules, "aiak_training_llm.models.qwen3_5.fused_lm_attn_d256", stub)
    lb = _load("aiak_training_llm/models/qwen3_5/lm_attn_balance.py", "lm_attn_balance_ov25_test")

    bal_lens = [[2048, 2048]] * 4
    bal_starts = [[0, 2048]] * 4
    assert (
        lb._build_plan_from_seqlens(
            bal_lens, bal_starts, my_rank=0, T_local=4096, device=torch.device("cpu"), group=None
        )
        is None
    )

    all_seqlens = [[8192]] + [[1024] * 8 for _ in range(7)]
    all_starts = [[0]] + [[i * 1024 for i in range(8)] for _ in range(7)]
    plans = [
        lb._build_plan_from_seqlens(
            all_seqlens, all_starts, my_rank=r, T_local=8192, device=torch.device("cpu"), group=None
        )
        for r in range(8)
    ]
    assert all(p is not None for p in plans)
    for r in range(8):
        for d in range(8):
            assert plans[r].send_splits[d] == plans[d].recv_splits[r]
        assert plans[r].total_send == sum(plans[r].send_splits) == 8192 * lb._NUM_SLICES
        assert plans[r].total_recv == sum(plans[r].recv_splits) == int(plans[r].cu_recv[-1])
    for r in range(8):
        cu = plans[r].cu_recv.tolist()
        lens_r = [cu[i + 1] - cu[i] for i in range(len(cu) - 1)]
        assert 8192 in lens_r


def test_ov25_presets_and_quick_start_scripts():
    qs_dir = ROOT / "examples/llava_onevision2_5/quick_start"
    presets_dir = qs_dir / "presets"
    for name in ("ov25_4b.json", "ov25_35b_a3b.json"):
        data = json.loads((presets_dir / name).read_text())
        env = data["environment"]
        assert len(env) > 0
        for k, v in env.items():
            assert k.startswith("OV_2_5_OPT_"), f"{name}: unexpected key {k}"
            assert isinstance(v, str) and v != ""

    for name in ("quick_start_ov25.sh", "quick_start_ov25_9b.sh", "quick_start_ov25_35b_a3b.sh"):
        text = (qs_dir / name).read_text()
        assert "OV_2_5_PRESET" in text, f"{name} missing OV_2_5_PRESET loader"
