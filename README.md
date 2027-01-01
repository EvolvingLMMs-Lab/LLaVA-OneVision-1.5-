<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="asset/llava_onevision_2_5_black.gif">
    <source media="(prefers-color-scheme: light)" srcset="asset/llava_onevision_2_5_white.gif">
    <img alt="LLaVA-OneVision-2.5" src="asset/llava_onevision_2_5_white.gif" width="720" style="max-width: 100%;">
  </picture>
</p>

**A unified multimodal model with open data, code, and weights**

> 🌟 The core work on this project is led by [Glint Lab](https://www.glint-mvt.com).

<p>
🤗 <samp><b>2.5</b></samp> <a href="https://arxiv.org/abs/2612.38897">Paper</a> · <a href="https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5">Code</a> · <a href="https://huggingface.co/collections/lmms-lab-encoder/llava-onevision-25">Models</a> · <a href="https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-2.5-Streaming-Data">Streaming QA</a> · <a href="https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-2.5-Long-Video-Caption-Data">Long Video Captions</a> · <a href="https://evolvinglmms-lab.github.io/LLaVA-OneVision-2.5/">Homepage</a> · <a href="asset/xiaohongshu_group.jpeg">Xiaohongshu Group</a><br>
🤗 <samp><b>2.0</b></samp> <a href="https://arxiv.org/pdf/2605.25979">Paper</a> · <a href="https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5/tree/2.0">Code</a> · <a href="https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct">Models</a> · <a href="https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-2-Data">Datasets</a> · <a href="https://evolvinglmms-lab.github.io/LLaVA-OneVision-2.5/ov2.html">Homepage</a> · <a href="https://huggingface.co/spaces/FeilongTang/OneVision-Encoder-Codec-View">Codec&nbsp;Playground</a> · <a href="https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/llava_onevision2/">vLLM</a> · <a href="https://discord.gg/PmdGHMFNP">Discord</a><br>
🤗 <samp><b>1.5</b></samp> <a href="https://arxiv.org/abs/2509.23661">Paper</a> · <a href="https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5/tree/1.5">Code</a> · <a href="https://huggingface.co/collections/lmms-lab/llava-onevision-15-68d385fe73b50bd22de23713">Models</a> · <a href="https://huggingface.co/collections/lmms-lab/llava-onevision-15-68d385fe73b50bd22de23713">Datasets</a> · <a href="https://www.anxiangsir.com/pages/llava_onevision1_5/">Homepage</a> · <a href="https://huggingface.co/docs/transformers/main/model_doc/llava_onevision1_5">Transformers</a> · <a href="https://docs.nvidia.com/nemo/automodel/nightly/model-coverage/vlm/lmms-lab/llava-onevision.html">NeMo</a> · <a href="https://discord.gg/PmdGHMFNP">Discord</a>
</p>

---

## News
- 2026-12-20: Released the LLaVA-OneVision-2.5 [Technical Report](https://arxiv.org/abs/2612.38897), models, and training code.
- 2026-11-05: Thanks to [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) for making [LLaVA-OneVision-2-4B](examples/llava_onevision2/quick_start_4b/quick_start.sh) SFT 2.2–3.0× faster! See [Training Acceleration](#training-acceleration) for details.
- 2026-04-30: Released LLaVA-OneVision-2 with the [LLaVA-OneVision-2-VideoCaption](#datasets) and [LLaVA-OneVision-2-Spatial](#datasets) datasets.
- 2026-02-10: Released [OneVision-Encoder](https://huggingface.co/collections/lmms-lab-encoder/onevision-encoder-6978aeb2bbe1aa13fad12d4c) — codec-aligned vision encoders, with [Technical Report](https://arxiv.org/abs/2602.08683).
- 2025-12-11: Released RL recipe for LLaVA-OneVision-1.5, with [Project](https://mvp-ai-lab.github.io/LLaVA-OneVision-1.5-RL/), [Code](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-1.5-RL), [Data](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-1.5-RL-Data), and [Model](https://huggingface.co/mvp-lab/LLaVA-OneVision-1.5-8B-RL).
- 2025-09-30: Released the LLaVA-OneVision-1.5 [Technical Report](https://arxiv.org/abs/2509.23661).


## Contents
<!-- TOC -->
- [Introduction](#introduction)
- [Results](#evaluation-results)
- [Method](#method)
- [Models](#models)
- [Datasets](#datasets)
- [Training](#training)
- [Training Acceleration](#training-acceleration)
- [Citation](#citation)
- [License](#license)
- [Acknowledgement](#acknowledgement)
- [LLaVA-OneVision-2.0](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2/tree/2.0)
- [LLaVA-OneVision-1.5](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-1.5/tree/1.5)

## Introduction

**LLaVA-OneVision-2.5** supports single images, multiple images, and video. The [4B](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct) and [9B](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-9B-Instruct) models process live video at up to 30 fps and decide each second whether to wait or respond. Each model uses the same weights and chat template for offline and streaming video.

**LLaVA-OneVision-2** is an open 8B model for images, long videos, and spatial reasoning. The release includes data, encoders, training code, checkpoints, and logs.

### 🎬 Visual tokens from the video bitstream

OneVision-Encoder and OneVision-Encoder-Lang expose motion vectors and residuals from the video codec. OV2.5 uses their bit costs to allocate time windows. Within each window, **Adaptive Peak-Canvas (APC)** selects a frame independently for each spatial location. That way, repeated motion in one part of the frame cannot use up the budget for the rest of the scene.

### 🧊 Watching while answering

The 4B and 9B models process images, recorded video, and live streams at native resolution without task-specific adapters.

- **Duplex inference.** The parent keeps watching while a child decoder generates a response. The parent then stores the completed answer in memory.
- **Joint training.** Offline and streaming samples share one sequence format and can be packed into the same batch.
- **Visual tasks.** The models support long-video understanding, document OCR, and 3D spatial reasoning.

### 🚀 Open data and training

The [datasets](#datasets) section lists two releases for each model generation.

- **LLaVA-OneVision-2.5-Streaming-Data** — timestamped streaming questions and answers for full-length videos
- **LLaVA-OneVision-2.5-Long-Video-Caption-Data** — timestamped segment descriptions for 180,497 long videos (text annotations only)
- **LLaVA-OneVision-2-VideoCaption** — dense video captions
- **LLaVA-OneVision-2-Spatial** — 3D spatial reasoning
- **LLaVA-OneVision-1.5-Mid-Training-85M** — 85 million concept-balanced samples for mid-training
- **LLaVA-OneVision-1.5-Instruct** — the full instruction-tuning mixture

We also provide encoder weights, training scripts, and configuration files to reproduce the training pipeline.

## Evaluation Results

<details open>
<summary><strong>LLaVA-OneVision-2.5</strong> (9B / 4B) · Offline video, streaming video, and image understanding</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="asset/llava_onevision2_5_performance_dark_anim.svg?v=2">
    <source media="(prefers-color-scheme: light)" srcset="asset/llava_onevision2_5_performance_light_anim.svg?v=2">
    <img src="asset/llava_onevision2_5_performance_light_anim.svg?v=2" width="980" alt="LLaVA-OneVision-2.5 (9B / 4B) benchmark results for offline video, streaming video, and image understanding">
  </picture>
</p>

**Fig. 1.** OV2.5 (green) and Qwen3.5 (blue) on 15 image benchmarks. The left panel compares the 9B models and the right panel compares the 4B models.

</details>

<details>
<summary><strong>LLaVA-OneVision-2</strong> (8B) · Video, spatial reasoning, images, and object tracking</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="asset/llava_onevision2_performance_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="asset/llava_onevision2_performance_light.svg">
    <img src="asset/llava_onevision2_performance_light.svg" width="980" alt="LLaVA-OneVision-2 (8B) benchmark results for video, spatial reasoning, images, and object tracking">
  </picture>
</p>

</details>

<details>
<summary><strong>LLaVA-OneVision-1.5</strong> (8B / 4B) · General VQA, reasoning, OCR, and charts</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="asset/llava_onevision1_5_performance_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="asset/llava_onevision1_5_performance_light.svg">
    <img src="asset/llava_onevision1_5_performance_light.svg" width="980" alt="LLaVA-OneVision-1.5 (8B / 4B) benchmark results for general VQA, reasoning, OCR, and charts">
  </picture>
</p>

</details>

## Method

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="asset/ov25_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="asset/ov25_architecture.svg">
  <img src="asset/ov25_architecture.svg" width="1200" alt="APC assembles video frames into canvases. A vision transformer encodes each canvas and a projector sends visual tokens to Qwen3.5.">
</picture>

**Fig. 2.** How OV2.5 processes a video of a horse jumping a fence. The blue I-canvas keeps the entire anchor frame. The green P-canvas combines blocks from different frames, with border colors indicating the source frame. The vision transformer (ViT) encodes each canvas independently using the original coordinates of each block. The projector merges each 3 × 3 group of patches into one visual token. Qwen3.5 uses these tokens and the question to generate an answer.

### Adaptive Peak-Canvas (APC) tokenization

<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="asset/method_apc_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="asset/method_apc.svg">
    <img src="asset/method_apc.svg" alt="Overview of Adaptive Peak-Canvas (APC): adaptive temporal allocation, per-window peak selection, and P-canvas packing" width="1000">
  </picture>
</p>

**Fig. 3.** Both methods select 12 blocks in the first window. Global Top-K covers seven grid locations. APC covers all 12.

**APC** allocates a fixed budget of `C` canvases, or `C · N_v` visual tokens. Each **I-canvas** contains one full RGB frame. Each **P-canvas** packs one 3 × 3 patch block per grid location, producing `N_v = Q` tokens.

- **Allocate time windows.** APC uses the number of bits spent encoding motion vectors and residuals to distribute P-canvases across the video.
- **Select a frame at each location.** For each grid location `q`, APC picks the frame with the highest score in the window, `t_q* = argmax_t s_{t,q}`. Each of the `Q` locations appears exactly once.
- **Preserve source coordinates.** The ViT uses 3D RoPE and the language model uses M-RoPE to encode block positions. Offline, APC distributes the budget over the whole video. In streaming mode, it uses only frames received so far and emits `2N_v` tokens per second at input rates up to 30 fps.

### Duplex streaming with fork-and-commit

<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="asset/method_duplex_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="asset/method_duplex.svg">
    <img src="asset/method_duplex.svg" alt="Duplex streaming: codec canvases and fork-and-commit inference" width="1000">
  </picture>
</p>

**Fig. 4.** When the horse clears the fence, the child starts answering while the parent continues to process video. The parent inserts the completed answer as memory `M₁` before the next pair of canvases.

The parent processes one second of video at a time. It predicts `⟨s⟩` to stay silent or `⟨R⟩` to respond. On `⟨R⟩`, it forks a child decoder from the snapshot `S_t = H_t ⊕ ⟨R⟩`. The two branches share weights `θ`, and the child starts with the KV cache and recurrent states from that snapshot. Once the child finishes generating the answer, the parent commits it as a memory block `M`.

### Joint offline and streaming training

<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="asset/method_training_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="asset/method_training.svg">
    <img src="asset/method_training.svg" alt="Unified offline and online training in LLaVA-OneVision-2.5" width="1000">
  </picture>
</p>

**Fig. 5.** The offline sample (top) supervises only the answer. The streaming sample (bottom) also supervises the silence and response tokens in the current window.

Both sample types use standard autoregressive sequences and share a batch.

- **Offline QA.** The question precedes the video canvases. Cross-entropy loss applies to the answer `A`.
- **Streaming QA.** Each trigger time `τ_k` defines a separate sample `X_k` that ends at the trigger, matching the information available at inference. Earlier turns contribute response markers and completed memories `M_j`. The loss covers only the current answer `A_k` and control tokens in the active window `W_k`.
- **SBFL** adds class-balanced focal loss (`γ = 2`) on silence and response tokens to the answer cross-entropy.

## Models

| Model                           | HF Link                                                                                                                                                                                                                                                       |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| LLaVA-OneVision-2.5-4B-Instruct | [![HF / 2.5-4B-Instruct](https://img.shields.io/badge/%F0%9F%A4%97_HF-2.5--4B--Instruct-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct) |
| LLaVA-OneVision-2.5-9B-Instruct | [![HF / 2.5-9B-Instruct](https://img.shields.io/badge/%F0%9F%A4%97_HF-2.5--9B--Instruct-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-9B-Instruct) |
| LLaVA-OneVision-2-8B-Instruct | [![HF / 8B-Instruct](https://img.shields.io/badge/%F0%9F%A4%97_HF-8B--Instruct-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct)                                                         |
| Mage-VL-4B | [![HF / Mage-VL-4B](https://img.shields.io/badge/%F0%9F%A4%97_HF-Mage--VL--4B-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/microsoft/Mage-VL) |
| LLaVA-OneVision-1.5-4B-Instruct | [![HF / 4B-Instruct](https://img.shields.io/badge/%F0%9F%A4%97_HF-4B--Instruct-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/lmms-lab/LLaVA-OneVision-1.5-4B-Instruct)                                                                 |
| LLaVA-OneVision-1.5-8B-Instruct | [![HF / 8B-Instruct](https://img.shields.io/badge/%F0%9F%A4%97_HF-8B--Instruct-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/lmms-lab/LLaVA-OneVision-1.5-8B-Instruct)                                                                 |
| OneVision-Encoder               | [![HF / OneVision-Encoder](https://img.shields.io/badge/%F0%9F%A4%97_HF-OneVision--Encoder-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/lmms-lab-encoder/onevision-encoder-large)                                                     |
| OneVision-Encoder-Lang          | [![HF / OneVision-Encoder-Lang](https://img.shields.io/badge/%F0%9F%A4%97_HF-OneVision--Encoder--Lang-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/lmms-lab-encoder/onevision-encoder-large-lang)                                     |

## Datasets

| Description                          | Link                                                                                                                                                                                                                                                                            | Status                                                                                                          |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| LLaVA-OneVision-2.5-Streaming-Data | [![HF / Streaming-Data](https://img.shields.io/badge/%F0%9F%A4%97_HF-Streaming--Data-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-2.5-Streaming-Data)                                                      | ![Available](https://img.shields.io/badge/Available-22C55E?style=for-the-badge)                                  |
| LLaVA-OneVision-2.5-Long-Video-Caption-Data | [![HF / Long-Video-Caption](https://img.shields.io/badge/%F0%9F%A4%97_HF-Long--Video--Caption-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-2.5-Long-Video-Caption-Data) | ![Available](https://img.shields.io/badge/Available-22C55E?style=for-the-badge) |
| LLaVA-OneVision-2-VideoCaption     | [![HF / VideoCaption](https://img.shields.io/badge/%F0%9F%A4%97_HF-VideoCaption-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-2-Data/tree/main/mid_training_video)                                                      | ![Available](https://img.shields.io/badge/Available-22C55E?style=for-the-badge)                                  |
| LLaVA-OneVision-2-Spatial          | [![HF / Spatial](https://img.shields.io/badge/%F0%9F%A4%97_HF-Spatial-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-2-Data/tree/main/spatial)                                                                           | ![Available](https://img.shields.io/badge/Available-22C55E?style=for-the-badge)                                  |
| LLaVA-OneVision-1.5-Mid-Training-85M | [![HF / Mid-Training 85M](https://img.shields.io/badge/%F0%9F%A4%97_HF-Mid--Training_85M-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-1.5-Mid-Training-85M)                                                            | ![Available](https://img.shields.io/badge/Available-22C55E?style=for-the-badge)                                  |
| LLaVA-OneVision-1.5-Instruct         | [![HF / Instruct-Data](https://img.shields.io/badge/%F0%9F%A4%97_HF-Instruct--Data-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-1.5-Instruct-Data)                                                                     | ![Available](https://img.shields.io/badge/Available-22C55E?style=for-the-badge)                                  |

## Training

The demos run on one node by default. See [README_ov25.md](README_ov25.md) for checkpoint conversion, architecture details, and multi-stage training.

### 1. Build the training environment

Build the image from the repository root. The [Dockerfile](dockerfile) uses NVIDIA PyTorch 25.04 with `flash-linear-attention==0.5.1`, `transformers==5.7.0`, and `megatron-energon==5.0.0`.

```bash
docker build -t llava_megatron:ov25 -f dockerfile .
```

Mount the repository in the container and run the remaining commands from its root in the same Bash session.

### 2. Prepare the 4B or 9B demo

Set `SIZE` to `4B` or `9B`. Both models use the same packed demo dataset and conversion script. The final step shards the Gated DeltaNet (GDN) weights by attention head for `TP4 PP1` and copies the checkpoint marker into the new directory.

```bash
export AIAK_TRAINING_PATH="$PWD"
SIZE=4B
case "$SIZE" in
  4B)
    BUNDLE=./ov25_quickstart
    HF_DIR=$BUNDLE/llava_onevision2_5_4b_streaming_tokenizer
    ;;
  9B)
    BUNDLE=./ov25_quickstart_9b
    HF_DIR=$BUNDLE/llava_onevision2_5_9b_hf
    ;;
esac
MCORE=$BUNDLE/llava_onevision2_5_${SIZE,,}_mcore_tp4pp1

hf download "lmms-lab-encoder/LLaVA-OneVision-2.5-${SIZE}-Instruct" --local-dir "$HF_DIR"
hf download --repo-type dataset lmms-lab-encoder/ov2_quickstart --local-dir "$BUNDLE"

bash examples/llava_onevision2_5/convert/convert_4b_ov25_hf_to_mcore.sh \
    "$HF_DIR" "${MCORE}_raw" 4 1
PYTHONPATH=aiak_megatron:. python \
    tools/convert_checkpoint/custom/llava_onevision2/qwen3_5_gdn_head_tp.py shard \
    "${MCORE}_raw/release" "$MCORE/release" && \
    cp "${MCORE}_raw/latest_checkpointed_iteration.txt" "$MCORE/"
```

### 3. Choose a single-node OV2.5 training script

#### Full fine-tuning on 8 GPUs

For the demo, choose the 4B or 9B script that matches the checkpoint from step 2. All three scripts use Muon and packed offline data by default.

| Model | Task | Default parallelism | Launch script |
|---|---|---|---|
| **4B** | SFT with streaming support | `TP4 PP1 DP2` | [`quick_start_ov25.sh`](examples/llava_onevision2_5/quick_start/quick_start_ov25.sh) |
| **9B** | SFT with streaming support | `TP4 PP1 DP2` | [`quick_start_ov25_9b.sh`](examples/llava_onevision2_5/quick_start/quick_start_ov25_9b.sh) |
| **35B-A3B** | Stage 3 MoE SFT | `TP1 PP1 DP8 EP8` | [`quick_start_ov25_35b_a3b.sh`](examples/llava_onevision2_5/quick_start/quick_start_ov25_35b_a3b.sh) |

- **4B and 9B** enable SBFL by default. The demo contains only offline samples. For streaming training, set `DATA_PATH` to a packed dataset configuration that includes streaming samples.
- **9B** enables vision recomputation by default (`VISION_RECOMPUTE=1`).
- **35B-A3B** routes each token to 8 of 256 experts. Data parallelism (`DP8`) and expert parallelism (`EP8`) share the same 8 GPUs.

#### Staged training and 64K sequences on 8 GPUs

For 2B and 4B, run stage 0 first and load the resulting checkpoint for stage 1. The language model stays frozen in both stages.

| Task | Model | Trainable parameters | Packed | Launch script |
|---|---|---|---|---|
| Stage 0 · Alignment | **2B** | Adapter only | No | [`ov25_2b_stage_1_alignment_adapter_only.sh`](examples/llava_onevision2_5/quick_start/ov25_2b_stage_1_alignment_adapter_only.sh) |
| Stage 0 · Alignment | **4B** | Adapter only | No | [`ov25_stage_1_alignment_adapter_only.sh`](examples/llava_onevision2_5/quick_start/ov25_stage_1_alignment_adapter_only.sh) |
| Stage 1 · Continued training | **2B** | ViT and adapter | Yes | [`ov25_2b_stage_vit_adapter_packed_muon.sh`](examples/llava_onevision2_5/quick_start/ov25_2b_stage_vit_adapter_packed_muon.sh) |
| Stage 1 · Continued training | **4B** | ViT and adapter | Yes | [`ov25_stage_vit_adapter_packed_muon.sh`](examples/llava_onevision2_5/quick_start/ov25_stage_vit_adapter_packed_muon.sh) |
| 64K sequences | **4B** | Adapter only | Yes | [`ov25_packed64k_tp4_sp.sh`](examples/llava_onevision2_5/quick_start/ov25_packed64k_tp4_sp.sh) |

The separate **64K** example packs 65,536 tokens per sequence and uses tensor parallelism (`TP4`) with sequence parallelism (`SP`).

#### 4B smoke tests on 1 GPU

Use a `TP1 PP1` checkpoint to check the forward pass, backward pass, and loss over **5 steps**. Both scripts update only the adapter.

| Data format | Default sequence length (tokens) | Launch script |
|---|---:|---|
| Unpacked | 4,096 | [`smoke_stage1_ov25_1gpu.sh`](examples/llava_onevision2_5/quick_start/smoke_stage1_ov25_1gpu.sh) |
| Packed | 8,192 | [`smoke_stage1_ov25_packed_1gpu.sh`](examples/llava_onevision2_5/quick_start/smoke_stage1_ov25_packed_1gpu.sh) |

#### Run the demo on 8 GPUs

Run the command for the model you prepared in step 2.

```bash
# 4B
bash examples/llava_onevision2_5/quick_start/quick_start_ov25.sh
```

```bash
# 9B
bash examples/llava_onevision2_5/quick_start/quick_start_ov25_9b.sh
```

The 9B script reads the tokenizer from `./ov25_quickstart_9b/llava_onevision2_5_9b_hf` by default. If you downloaded it elsewhere, set `TOKENIZER_PATH`.

For multi-node training, set `LIST_IP="ip1 ip2 ..."` for the staged and 64K scripts. The 9B and 35B-A3B launchers use `NNODES`, `NODE_RANK`, and `MASTER_ADDR`. The 4B full fine-tuning demo runs on one node only.

After training, use [`convert_4b_ov25_mcore_to_hf.sh`](examples/llava_onevision2_5/convert/convert_4b_ov25_mcore_to_hf.sh) to export the checkpoint to Hugging Face format. The script identifies 2B, 4B, 9B, and 27B models by the embedding dimension. See [README_ov25.md](README_ov25.md) for details.

## Training Acceleration

[ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) optimizations are off by default. Choose an OV2.5 preset by model or an OV2.0 preset by GPU architecture.

| Model | GPUs | Preset | Speedup | Peak memory per GPU |
|---|---|---|---:|---:|
| OV2.5-4B Dense (131K) | 8 × B200 | `OV_2_5_PRESET=ov25_4b` | **2.37×** | 45.8 GiB |
| OV2.5-35B-A3B MoE (102K) | 8 × B200 | `OV_2_5_PRESET=ov25_35b_a3b` | **2.55×** | 141.2 GiB |
| OV2.0-4B | 8 × Blackwell | `OV2_PRESET=blackwell` | **3.0×** | 157.6 GiB |
| OV2.0-4B | 8 × Hopper 80 GB | `OV2_PRESET=hopper_80g` | **2.2×** | 74.8 GiB |

[OV2.5 results](docs/faster_training_ov25.md) measure end-to-end speedup over 1,000 training steps. [OV2.0 results](docs/faster_training.md) use the 4B fine-tuning example.

<details>
<summary>Launch commands in table order (choose one)</summary>

```bash
OV_2_5_PRESET=ov25_4b bash examples/llava_onevision2_5/quick_start/quick_start_ov25.sh 4 1 131072 1 4
```

```bash
OV_2_5_PRESET=ov25_35b_a3b bash examples/llava_onevision2_5/quick_start/quick_start_ov25_35b_a3b.sh
```

[Install `flash-attn-4`](docs/faster_training.md) before running either OV2.0 command.

```bash
OV2_PRESET=blackwell bash examples/llava_onevision2/quick_start_4b/quick_start.sh
```

```bash
OV2_PRESET=hopper_80g bash examples/llava_onevision2/quick_start_4b/quick_start.sh
```

</details>

## Contributors
Thanks so much to all of our amazing contributors!

<!-- readme: collaborators,contributors,jiankangdeng/- -start -->
<p align="center">
  <a href="https://evolvinglmms-lab.github.io/LLaVA-OneVision-2.5/projects/index.html#contributors">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="asset/contributors_dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="asset/contributors_light.svg">
      <img src="asset/contributors_light.svg" alt="Contributors ranked by commit count" />
    </picture>
  </a>
  <br />
  <a href="https://evolvinglmms-lab.github.io/LLaVA-OneVision-2.5/projects/index.html#contributors"><strong>Explore all contributors &rarr;</strong></a>
</p>
<!-- readme: collaborators,contributors,jiankangdeng/- -end -->

## Citation

If you find LLaVA-OneVision-2.5 or LLaVA-OneVision-2 useful in your research, please cite the following papers:

```bibtex
@misc{xie2026llavaonevision25codec,
  title         = {LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence},
  author        = {Yin Xie and Yunyao Yan and Weisong Liu and Feilong Tang and Zijun Li and Kaicheng Yang and Yize Liu and Weiyang Jin and Xinjie Zhang and Xiaoyi Zhang and Xiangru Chen and Yifei Shen and Han Wang and Senqiao Yang and Ming Hu and Xiang An and Manyuan Zhang and Liangchen Liu and Ruqi Huang and Zheyu Yang and Zhangquan Chen and Yuwei Niu and Bin Qin and Zimin Ran and Sihan Xu and Zerui Chen and Xiuwei Zhao and Changrui Chen and Dehua Song and Keming Wu and De Song and Mengdi Xu and Zongyuan Ge and Ziwei Liu and Ziyong Feng and Jiankang Deng},
  year          = {2026},
  eprint        = {2612.38897},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.38897}
}

@misc{an2026llavaonevision2nextgenerationperceptualintelligence,
  title         = {LLaVA-OneVision-2: Towards Next-Generation Perceptual Intelligence},
  author        = {Xiang An and Yin Xie and Feilong Tang and Yunyao Yan and Huajie Tan and Didi Zhu and Changrui Chen and Xiuwei Zhao and Bin Qin and Kaicheng Yang and Yifei Shen and Yuanhan Zhang and Kaichen Zhang and Wenkang Zhang and Zheng Cheng and Nansen Zhang and Chunsheng Wu and Chunjiang Ge and Zimin Ran and Dehua Song and Chunyuan Li and Shikun Feng and Ming Hu and Zhangquan Chen and Junbo Niu and Bo Li and Ziyong Feng and Ziwei Liu and Zongyuan Ge and Jiankang Deng},
  year          = {2026},
  eprint        = {2605.25979},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2605.25979}
}

@misc{an2025llavaonevision15fullyopenframework,
  title         = {LLaVA-OneVision-1.5: Fully Open Framework for Democratized Multimodal Training},
  author        = {Xiang An and Yin Xie and Kaicheng Yang and Wenkang Zhang and Xiuwei Zhao and Zheng Cheng and Yirui Wang and Songcen Xu and Changrui Chen and Didi Zhu and Chunsheng Wu and Huajie Tan and Chunyuan Li and Jing Yang and Jie Yu and Xiyao Wang and Bin Qin and Yumeng Wang and Zizhen Yan and Ziyong Feng and Ziwei Liu and Bo Li and Jiankang Deng},
  year          = {2025},
  eprint        = {2509.23661},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2509.23661}
}

@misc{tang2026onevisionencodercodecalignedsparsityfoundational,
  title         = {OneVision-Encoder: Codec-Aligned Sparsity as a Foundational Principle for Multimodal Intelligence},
  author        = {Feilong Tang and Xiang An and Yunyao Yan and Yin Xie and Bin Qin and Kaicheng Yang and Yifei Shen and Yuanhan Zhang and Chunyuan Li and Shikun Feng and Changrui Chen and Huajie Tan and Ming Hu and Manyuan Zhang and Bo Li and Ziyong Feng and Ziwei Liu and Zongyuan Ge and Jiankang Deng},
  year          = {2026},
  eprint        = {2602.08683},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2602.08683}
}

@article{li2025llavaonevisioneasyvisualtasktransfer,
  title         = {LLaVA-OneVision: Easy Visual Task Transfer},
  author        = {Bo Li and Yuanhan Zhang and Dong Guo and Renrui Zhang and Feng Li and Hao Zhang and Kaichen Zhang and Peiyuan Zhang and Yanwei Li and Ziwei Liu and Chunyuan Li},
  journal       = {Transactions on Machine Learning Research},
  year          = {2025},
  url           = {https://openreview.net/forum?id=zKv8qULV6n}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgement

We extend our sincere gratitude to the [**LoongForge**](https://github.com/baidu-baige/LoongForge) team from Baidu AI Cloud for providing the exceptional AIAK-based training framework. The outstanding capabilities of AIAK-Training-LLM and AIAK-Megatron have significantly accelerated our training process with remarkable efficiency. We are especially grateful for their citation of LLaVA-OneVision-2 and deeply appreciate their recognition and support.

We acknowledge the support of [Synvo AI](https://synvo.ai/) for contributing to the partial data annotation in this work, and also thank the maintainers and contributors of the following open-source projects, whose work greatly inspired and supported our research:

- LLaVA: Large Language-and-Vision Assistant — [LLaVA](https://github.com/haotian-liu/LLaVA)
- LLaVA-NeXT: Next-generation multi-modal assistant — [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT)
- lmms-eval: A standardized evaluation framework for Large Multimodal Models — [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval)
- Megatron-LM: Efficient, scalable training for large language models — [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- Qwen2.5-VL: Strong vision-language foundation model — [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL)
- InternVL: Open-source large-scale vision-language foundation model — [InternVL](https://github.com/OpenGVLab/InternVL)
- Qwen3: Next-generation Qwen LLM — [Qwen](https://github.com/QwenLM/Qwen)
- MetaCLIP: Scalable contrastive pretraining — [MetaCLIP](https://github.com/facebookresearch/MetaCLIP)
- FineVision: Open Data Is All You Need — [FineVision](https://huggingface.co/spaces/HuggingFaceM4/FineVision)
