<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="asset/llava_onevision_2_5_black.gif">
    <source media="(prefers-color-scheme: light)" srcset="asset/llava_onevision_2_5_white.gif">
    <img alt="LLaVA-OneVision-2.5" src="asset/llava_onevision_2_5_white.gif" width="720" style="max-width: 100%;">
  </picture>
</p>

**A Unified Vision Multimodal Model — Fully Open: Data, Code, and Weights**

> 🌟 The core work on this project is led by [Glint Lab](https://www.glint-mvt.com).

<p>
🤗 <samp><b>2.5</b></samp> <a href="https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct">4B Models</a> · <a href="https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-9B-Instruct">9B Models</a> · <a href="https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-2.5-Streaming-Data">Datasets</a> · <a href="https://evolvinglmms-lab.github.io/LLaVA-OneVision-2.5/">Technical Report</a> · <a href="https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5">Code</a> · <a href="https://evolvinglmms-lab.github.io/LLaVA-OneVision-2.5/">HomePage</a> · <a href="asset/xiaohongshu_group.jpeg">Xiaohongshu Group</a><br>
🤗 <samp><b>2.0</b></samp> <a href="https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct">Models</a> · <a href="https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-2-Data">Datasets</a> · <a href="https://arxiv.org/pdf/2605.25979">Technical Report</a> · <a href="https://evolvinglmms-lab.github.io/LLaVA-OneVision-2.5/">HomePage</a> · <a href="https://huggingface.co/spaces/FeilongTang/OneVision-Encoder-Codec-View">Codec&nbsp;Playground</a> · <a href="https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/llava_onevision2/">vLLM</a> · <a href="https://discord.gg/PmdGHMFNP">Discord</a><br>
🤗 <samp><b>1.5</b></samp> <a href="https://huggingface.co/collections/lmms-lab/llava-onevision-15-68d385fe73b50bd22de23713">Models</a> · <a href="https://huggingface.co/collections/lmms-lab/llava-onevision-15-68d385fe73b50bd22de23713">Datasets</a> · <a href="https://arxiv.org/abs/2509.23661">Technical Report</a> · <a href="https://docs.nvidia.com/nemo/automodel/nightly/model-coverage/vlm/lmms-lab/llava-onevision.html">NeMo</a> · <a href="https://discord.gg/PmdGHMFNP">Discord</a>
</p>

---

## NEWS
- 2026-12-20: Released the LLaVA-OneVision-2.5 technical report, models, and training code.
- 2026-11-05: Thanks to [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) for making [LLaVA-OneVision-2-4B](examples/llava_onevision2/quick_start_4b/quick_start.sh) SFT 2.2–3.0× faster! See [Training Acceleration](#training-acceleration) for details.
- 2026-04-30: Released LLaVA-OneVision-2 — next-generation multimodal model, with new [LLaVA-OneVision-2-VideoCaption](#datasets) and [LLaVA-OneVision-2-Spatial](#datasets) datasets.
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
- [Training Acceleration](#training-acceleration)
- [Citation](#citation)
- [License](#license)
- [Acknowledgement](#acknowledgement)
- [LLaVA-OneVision-2.0](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2/tree/2.0)
- [LLaVA-OneVision-1.5](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-1.5/tree/1.5)


## Introduction

**LLaVA-OneVision-2.5** is the latest release of the family. [LLaVA-OneVision-2.5-4B-Instruct](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct) and [LLaVA-OneVision-2.5-9B-Instruct](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-9B-Instruct) are 4B and 9B models for single-image, multi-image and video input, trained for full-frame-rate **streaming** video at up to 30 fps: frames arrive one at a time, and at every step the model decides whether to stay silent or speak. The same weights and the same chat template serve both offline and streaming modes.

**LLaVA-OneVision-2** is the next-generation release of the LLaVA-OneVision family — a fully open 8B multimodal model that unifies image, long-form video, and spatial understanding under a single architecture, with the entire pipeline (data, encoders, training, checkpoints, logs) released end-to-end.

### 🎬 Codec-Native Visual Tokenization

**Video is not a uniformly sampled image sequence — it is a codec bitstream.** OneVision-Encoder and OneVision-Encoder-Lang expose a codec-stream interface, and OV2.5 builds **Adaptive Peak-Canvas (APC)** on top: decoder motion-vector and residual bit-costs drive exact-budget temporal allocation and per-location peak-frame selection, removing duplicated hotspots and spatial blind spots. Offline APC allocates adaptively; online APC runs causally per second at up to 30 fps with a fixed `2N_v` tokens/s — one tokenization for both offline and streaming video.

### 🧊 One Model, Watching While Answering

**Same weights, same chat template — offline video, streaming video, and images in one 4B/9B model family**, with native resolution and no task-specific adapters.

- **Fork-and-commit duplex inference** — the parent keeps perceiving at up to 30 fps while a forked child generates the complete answer; finished answers are committed back as memory
- **Unified offline–online training** — offline QA and streaming episodes share one sequence format and are jointly packed with SBFL
- **Full visual scope** — long video, images, document OCR, and 3D-aware spatial reasoning

### 🚀 Fully Open, Reproducible from Day One

Five datasets ship with the LLaVA-OneVision family — one new for 2.5, two new for 2, and two carried forward from 1.5:

- **LLaVA-OneVision-2.5-Streaming-Data** — timestamped streaming QA over full-length videos
- **LLaVA-OneVision-2-VideoCaption** — extremely dense video captions
- **LLaVA-OneVision-2-Spatial** — 3D-aware spatial reasoning
- **LLaVA-OneVision-1.5-Mid-Training-85M** — 85M concept-balanced mid-training corpus
- **LLaVA-OneVision-1.5-Instruct** — full instruction-tuning mixture

And unlike most "open" releases, *everything* ships alongside them: encoder weights, training code, configs, and data. Reproducible end to end.

## Evaluation Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="asset/llava_onevision2_5_performance_dark_anim.svg?v=2">
    <source media="(prefers-color-scheme: light)" srcset="asset/llava_onevision2_5_performance_light_anim.svg?v=2">
    <img src="asset/llava_onevision2_5_performance_light_anim.svg?v=2" width="980" alt="LLaVA-OneVision-2.5 Benchmark Comparison (9B and 4B)">
  </picture>
</p>

## Method

### Adaptive Peak-Canvas (APC) Codec-Stream Tokenization

<p align="left">
  <img src="asset/method_apc.svg" alt="Overview of Adaptive Peak-Canvas (APC): adaptive temporal allocation, per-window peak selection, and P-canvas packing" width="1000">
</p>

**Adaptive Peak-Canvas (APC)** replaces OV2.0's threshold-based *Readiness* with an exact budget of `C` canvases (`C · N_v` visual tokens): **I-canvases** keep full RGB anchors, while **P-canvases** pack motion-selected `3×3` blocks into `N_v = Q` tokens.

- **Bitstream-driven allocation** — motion-vector and residual bit-costs allocate adaptive P-windows within the exact `C` budget.
- **Peak-frame selection** — each spatial grid location takes its single peak frame `t_q* = argmax_t s_{t,q}`, giving complete `Q/Q` coverage without duplicated hotspots or spatial blind spots.
- **One causal tokenizer** — packed blocks keep source coordinates for ViT 3D RoPE and LLM M-RoPE; offline uses adaptive windows, while online runs causally per second at up to 30 fps with fixed `2N_v` tokens/s.

### Duplex Streaming with Fork-and-Commit

<p align="left">
  <img src="asset/method_duplex.svg" alt="Duplex streaming: codec canvases and fork-and-commit inference" width="1000">
</p>

Live video is processed in one-second steps. The parent predicts `⟨s⟩` (silence) or `⟨R⟩` (respond). On `⟨R⟩`, it **forks a child decoder** from snapshot `S_t = H_t ⊕ ⟨R⟩`, sharing parameters `θ`, KV cache, and recurrent states. The child generates a complete answer while the parent keeps ingesting frames; finished answers are committed back as memory blocks `M`. No trigger module, no paused perception, no split answer.

### Unified Offline–Online Training

<p align="left">
  <img src="asset/method_training.svg" alt="Unified offline and online training in LLaVA-OneVision-2.5" width="1000">
</p>

Training needs no runtime forking: offline and online samples are packed as standard autoregressive sequences in the same batches. **Offline QVA** places the question before the video's APC canvases and trains answer `A` with cross-entropy. **Online response-ended sample** `X_k` ends at response time `τ_k`, matching the inference snapshot `S_{τ_k}`; earlier responses appear only as `⟨R⟩` plus memory `M_j`, and unfinished ones are omitted. Loss covers only `A_k` and active-segment `W_k` control tokens. **SBFL** adds class-balanced focal loss (`γ = 2`) on `⟨s⟩`/`⟨R⟩` to answer cross-entropy; one sample per `τ_k` prevents future-frame leakage.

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
| LLaVA-OneVision-2-VideoCaption     | [![HF / VideoCaption](https://img.shields.io/badge/%F0%9F%A4%97_HF-VideoCaption-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-2-Data/tree/main/mid_training_video)                                                      | ![Available](https://img.shields.io/badge/Available-22C55E?style=for-the-badge)                                  |
| LLaVA-OneVision-2-Spatial          | [![HF / Spatial](https://img.shields.io/badge/%F0%9F%A4%97_HF-Spatial-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-2-Data/tree/main/spatial)                                                                           | ![Available](https://img.shields.io/badge/Available-22C55E?style=for-the-badge)                                  |
| LLaVA-OneVision-1.5-Mid-Training-85M | [![HF / Mid-Training 85M](https://img.shields.io/badge/%F0%9F%A4%97_HF-Mid--Training_85M-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-1.5-Mid-Training-85M)                                                            | ![Available](https://img.shields.io/badge/Available-22C55E?style=for-the-badge)                                  |
| LLaVA-OneVision-1.5-Instruct         | [![HF / Instruct-Data](https://img.shields.io/badge/%F0%9F%A4%97_HF-Instruct--Data-FF9D00?style=for-the-badge&labelColor=2D2D2D)](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-1.5-Instruct-Data)                                                                     | ![Available](https://img.shields.io/badge/Available-22C55E?style=for-the-badge)                                  |

## Training Acceleration

Training infrastructure optimizations by [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) make the 4B quick-start SFT 2.2–3.0× faster. Pick the preset that matches your GPUs:

| Preset | GPU Architecture | Peak memory per GPU | Speed-up |
|---|---|---|---|
| `blackwell` | Blackwell | 157.6 GiB | 3.0× |
| `hopper_80g` | Hopper | 74.8 GiB | 2.2× |

```bash
OV2_PRESET=blackwell bash examples/llava_onevision2/quick_start_4b/quick_start.sh
```

Without a preset, training runs exactly as before. See [docs/faster_training.md](docs/faster_training.md) for how to set up the environment for accelerated training and for details on each speed-up switch.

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
@misc{llavaonevision2026,
  title         = {LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence},
  author        = {{LLaVA-OneVision Contributors}},
  year          = {2026},
  note          = {Technical Report},
  url           = {https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5}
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
