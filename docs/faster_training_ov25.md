# Faster Training for LLaVA-OneVision-2.5 (4B Dense & 35B-A3B MoE)

Opt-in training speed-ups for the **LLaVA-OneVision-2.5** hybrid-attention recipes (Qwen3.5 GatedDeltaNet + full attention + ViT + Muon):

- **4B Dense long-sequence SFT** (`llava-onevision2_5-4b`, TP=4 + SP + GDN head-parallel, 131,072-token packed rows)
- **35B-A3B MoE stage-3 SFT** (`llava-onevision2_5-35b-a3b`, TP=1 + EP=8 + DP=8, 256 experts top-8, 102,400-token packed rows)

Every optimization sits behind an **`OV_2_5_OPT_*`** environment variable (completely separated from the OV2.0 `OV2_OPT_*` switches in [`docs/faster_training.md`](faster_training.md)). The quick-start scripts [`quick_start_ov25.sh`](../examples/llava_onevision2_5/quick_start/quick_start_ov25.sh), [`quick_start_ov25_35b_a3b.sh`](../examples/llava_onevision2_5/quick_start/quick_start_ov25_35b_a3b.sh), and [`quick_start_ov25_9b.sh`](../examples/llava_onevision2_5/quick_start/quick_start_ov25_9b.sh) support loading presets via `OV_2_5_PRESET=<name-or-json-path>`. With no `OV_2_5_OPT_*` variable set, training runs the baseline code path unchanged.

## Quick Start

| Model | Entry Script | Preset (`OV_2_5_PRESET`) | Benchmark Speed-up (8× B200) | 1,000-iter E2E Speed-up | Peak HBM (Baseline → Preset) |
|---|---|---|---|---|---|
| **OV2.5-4B Dense** | [`quick_start_ov25.sh`](../examples/llava_onevision2_5/quick_start/quick_start_ov25.sh) | `ov25_4b` | **2.61×** (`24.05 → 9.23 s/it`) | **2.37×** (`18.51 → 7.81 s/it`) | `48.2 → 45.8 GiB` |
| **OV2.5-35B-A3B MoE** | [`quick_start_ov25_35b_a3b.sh`](../examples/llava_onevision2_5/quick_start/quick_start_ov25_35b_a3b.sh) | `ov25_35b_a3b` | **2.53×** (`17.42 → 6.90 s/it`) | **2.55×** (`16.55 → 6.48 s/it`) | `146.1 → 141.2 GiB` |

```bash
# 4B Dense long-sequence SFT (8x B200, TP=4, seq=131072, GBS=4)
OV_2_5_PRESET=ov25_4b \
  bash examples/llava_onevision2_5/quick_start/quick_start_ov25.sh 4 1 131072 1 4

# 35B-A3B MoE stage-3 SFT (8x B200, TP=1, EP=8, seq=102400, GBS=8)
OV_2_5_PRESET=ov25_35b_a3b \
  bash examples/llava_onevision2_5/quick_start/quick_start_ov25_35b_a3b.sh
```

Explicit environment variable exports override entries in the preset JSON (unset or override any single `OV_2_5_OPT_*` variable to ablate or fall back to baseline behavior for that component).

---

## 1. OV2.5-4B Dense Long-Sequence Results (8× B200)

Measured on 8× B200 (`examples/llava_onevision2_5/quick_start/quick_start_ov25.sh 4 1 131072 1 4`, TP=4 + SP + GDN head-parallel, DP=2, GBS=4, full recomputation, Muon) on a 1,000-bin long-sequence production stage-3 fixture:

| Metric | Baseline | `ov25_4b` | Speed-up |
|---|---:|---:|---:|
| Step time, benchmark (alternating runs) | 24.05 s/it | **9.23 s/it** | **2.61×** |
| Step time, 1,000-iteration run (iters 11–1000) | 18.51 s/it | **7.81 s/it** | **2.37×** |
| GBS 2 / GBS 8 | 12.93 / 36.67 s/it | **4.61 / 15.50 s/it** | **2.80× / 2.37×** |
| 24-node estimate (DP=48, GBS=48) | 38.55 s/it | **12.29 s/it** | **3.14×** |
| MFU (2.25 PFLOP/s per GPU, 1,000-iter run) | 2.94 % | **6.96 %** | — |
| Peak allocated / reserved / NVML (1,000-iter run) | 48.2 / 50.3 / 55.0 GiB | **45.8 / 47.8 / 52.0 GiB** | — |

![4B waterfall speedup](../asset/faster_training_ov25_4b/fig1_waterfall_speedup.png)

![4B 1,000-iteration loss parity](../asset/faster_training_ov25_4b/fig2_e2e_1000iter_parity.png)

![4B balance, MFU, memory](../asset/faster_training_ov25_4b/fig3_balance_mfu_hbm.png)

---

## 2. OV2.5-35B-A3B MoE Stage-3 Results (8× B200)

Measured on 8× HGX B200 (180 GiB HBM, `TP=1, EP=8, DP=8, GBS=8`, production stage-3 arguments, `102,400`-token packed bins, starting from the stage-2 checkpoint):

| Metric | Baseline | `ov25_35b_a3b` | Speed-up |
|---|---:|---:|---:|
| Step time, benchmark | 17.425 s/it | **6.898 s/it** | **2.53×** |
| Step time, 1,000-iteration E2E (iters 11–1000) | 16.545 s/it | **6.476 s/it** | **2.55×** |
| 64-GPU estimate | 19.160 s/it | **6.625 s/it** | **2.89×** |
| Cross-rank arrival excess `E[max8]` / `E[max64]` | 4.02 s / 7.06 s | **0.118 s / 0.161 s** | **~44× less** |
| MFU (1,000-iter E2E) | 5.58 % | **14.26 %** | — |
| Peak allocated HBM | 146.12 GiB | **141.16 GiB** | — |

Across 1,000 iterations (8 passes over the fixture, crossing warmup end at iter 319 to peak LR `2.0e-5`), `lm_loss`, `load_balancing_loss`, and `grad_norm` stay inside the natural run-to-run noise band with zero skipped or NaN steps.

![35B waterfall speedup](../asset/faster_training_ov25_35b/fig1_waterfall_speedup.png)

![35B 1,000-iteration loss parity](../asset/faster_training_ov25_35b/fig2_e2e_1000iter_parity.png)

![35B balance, MFU, memory](../asset/faster_training_ov25_35b/fig3_balance_mfu_hbm.png)

---

## 3. Switch Reference (`OV_2_5_OPT_*`)

### Shared Infrastructure & Kernels (4B & 35B-A3B)

| Switch | What it does | 4B preset | 35B preset |
|---|---|---|---|
| `OV_2_5_OPT_HOST_SYNC_FREE=1` | Host-side batch metadata (`_opt_host`), pinned non-blocking copies, Gloo scalar MP reductions, device token-count accumulation, non-blocking FLA chunk indices | on | on |
| `OV_2_5_OPT_DEFER_LOSS_REDUCE=1` | Defer per-micro-batch logging DP all-reduces until after the last backward | on | on |
| `OV_2_5_OPT_DEVICE_CLIP=1` | Compute fp64 global L2 grad norm & clip scale on device without host sync | on | on |
| `OV_2_5_OPT_FLA_FIXED_NB=1` | Fix unused `NB` constexpr in FLA short kernels to prevent mid-run Triton recompiles | on | on |
| `OV_2_5_OPT_FLA_SM100_TUNED=1` | Pin repeatable sm100-benchmarked Triton configs for 12 FLA GDN / conv1d / norm kernels | off | on |
| `OV_2_5_OPT_FUSED_VIT_ROPE=1` | Bitwise-exact bf16 Triton ViT RoPE on cached `cos_`/`sin_` tables | on | on |
| `OV_2_5_OPT_VISION_BALANCE=1` | Enable `--vision-dp-balance` from the environment | (default on) | on |
| `OV_2_5_OPT_VISION_BALANCE_QUAD=1` | Deterministic quadratic-cost (`n + n^2/C`) LPT ViT DP balance with text-only rank participation | on | on |
| `OV_2_5_OPT_VISION_EXPAND_FRAMES=1` | Split multi-frame `[T>1, H, W]` grids into per-frame items when `frame_windows_size == 1` | off | on |
| `OV_2_5_OPT_QUACK_CE=1` | Vocab-parallel (`TP=1` & `TP>1`) masked chunked bf16 linear + Triton fp32 online-softmax CE on active labels only (`OV_2_5_OPT_QUACK_CE_CHUNK`, default `4096`) | on | on |
| `OV_2_5_OPT_CE_INT32_CHUNKS=1` | Cap chunked CE token count at `(2^31 - 1) // vocab` to avoid 64-bit `torch.compile` recompiles | off | on |
| `OV_2_5_OPT_LM_TRITON_ATTN=1` | Blackwell (`sm100`) TMA Triton causal varlen GQA `head_dim=256` LM attention (zero host syncs, atomic-free backward) | on | on |
| `OV_2_5_OPT_LM_ATTN_DKDV_SPLIT=1` | Branchless 3-phase split-loop `dKdV` backward kernel for `LM_TRITON_ATTN` | on | on |
| `OV_2_5_OPT_CACHE_LM_ATTN_FWD=1` | Cache detached `(o, lse)` across activation checkpointing for LM full-attention layers | on | on |
| `OV_2_5_OPT_GDN_FUSED_LAYOUT=1` | Parameterized (`HK ∈ {4, 8, 16}, HV=2*HK, D=128`) coalesced Triton GDN QKVZ/conv/gate-beta layout kernels + single `causal_conv1d` | on | on |
| `OV_2_5_OPT_NO_BDA_FUSION=1` | Eager bias-dropout-add (`--no-bias-dropout-fusion`) to avoid FxGraph guard overhead on variable ViT chunk sizes | on | off |
| `OV_2_5_OPT_EMPTY_CACHE_LEVEL=<n>` | Override `--empty-unused-memory-level` | `0` | off |
| `OV_2_5_OPT_MANUAL_GC=<n>` | `gc.freeze()` + manual GC every `n` iterations on all ranks simultaneously | `100` | (script arg) |

### 4B Dense Long-Sequence Switches

| Switch | What it does | 4B preset |
|---|---|---|
| `OV_2_5_OPT_VIT_LOCAL_TP=1` | Hybrid Local-TP / TP4-no-SP ViT execution (gather TP weights once per micro-batch for normal chunks, zero per-layer TP collectives) | on |
| `OV_2_5_OPT_VIT_LOCAL_TP_MAX_PATCHES`, `_MAX_ATTN_SQ` | Patch count and squared-window-length routing thresholds for Local-TP | `65536`, `120000000` |
| `OV_2_5_OPT_VIT_LOCAL_TP_RECOMPUTE_THRESH`, `OV_2_5_OPT_VIT_TP4_RECOMPUTE_THRESH` | Skip redundant inner per-layer ViT recompute below these chunk sizes | `8192`, `65536` |
| `OV_2_5_OPT_VIT_TRITON_ATTN=1`, `OV_2_5_OPT_VIT_TRITON_MIN_PATCHES` | Blackwell TMA Triton non-causal varlen `head_dim=64` ViT attention | on, `3000` |
| `OV_2_5_OPT_VIT_FUSE_ROW_BIAS=1` | Fuse `LocalTPRowLinear` bias into the cuBLAS GEMM epilogue | on |
| `OV_2_5_OPT_VIT_FUSED_QKV_ROPE=1` | Single bitwise-exact Triton kernel fusing ViT QKV unpack + interleaved RoPE + contiguous V | on |

### 35B-A3B MoE Switches

| Switch | What it does | 35B preset |
|---|---|---|
| `OV_2_5_OPT_MUON_FAST=1`, `OV_2_5_OPT_MUON_A2A=1`, `OV_2_5_OPT_MUON_LEAN=1` | Batched all-to-all distributed Muon with bounded-memory chunked Newton-Schulz and DP=1 shortcut | on |
| `OV_2_5_OPT_FUSED_RMSNORM=1` | Single-pass Triton zero-centered RMSNorm forward and backward | on |
| `OV_2_5_OPT_MOE_SYNC_FREE_SELECT=1` | Replace `masked_select` in unfused dropless MoE permute/unpermute with `torch.nonzero_static` | on |
| `OV_2_5_OPT_MOE_GATHER_FUSION=1` | Deterministic atomic-free gather-sum MoE unpermute and permute backward | on |
| `OV_2_5_OPT_MOE_FAST_TOPK=1` | Fused Triton `E=256, K=8` top-k softmax router | on |
| `OV_2_5_OPT_VIT_CUDNN_ATTN=1` | Route packed ViT attention through TE's cuDNN FusedAttention backend while keeping LM attention on flash | on |
| `OV_2_5_OPT_VIT_FUSED_BIAS_GELU=1` | Exact fused bf16 bias+GELU kernel for ViT MLP | on |
| `OV_2_5_OPT_LM_ATTN_DP_BALANCE=1` | Split packed sub-sequences into 8 GQA `(2 Q, 1 KV)` slices and schedule via `L^2` LPT across DP ranks with FP32 partial `dK`/`dV` reduction | on |
| `OV_2_5_OPT_CACHE_GDN_FWD=1`, `OV_2_5_OPT_CACHE_GDN_BUDGET_GIB` | Bitwise-identical caching of detached GDN outputs across checkpointing under a live HBM budget (default `6.5` GiB) | on, `6.5` |
