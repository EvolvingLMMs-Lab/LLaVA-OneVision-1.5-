# LLaVA-OneVision-2.5 with the Qwen3.5-4B hybrid attention backbone

> This guide covers checkpoint conversion between **Hugging Face (HF) and Megatron-Core (MCore)**, model assembly, training, and troubleshooting. The commands use scripts from this repository. Adjust the paths to match your environment.

---

## 0. Model overview

OV2.5 pairs a **raw vision transformer (ViT)** with a **hybrid attention language model** extracted from the **Qwen3.5-4B VLM** for training with AIAK-Megatron. The ViT uses 16-pixel patches and `spatial_merge=3`. The language model uses linear GatedDeltaNet layers, full attention every fourth layer, 3D M-RoPE, and a partial rotary factor of 0.25.

Qwen3.5 introduces hybrid attention, M-RoPE, a vocabulary of 248,320 tokens, and new vision token IDs. These changes from Qwen3 require dedicated conversion and training code.

---

## 1. Training environment

- The `llava_megatron:26.07` training image includes **FLA (`flash-linear-attention` 0.5.1)**, which provides the Triton kernels for GatedDeltaNet.
- Run conversion and training inside `llava_megatron_container`. Mount the weights and datasets at `/models` and `/data` for these examples. The reference setup uses `--network host --ipc host --privileged --gpus all`.
- On the first run, Triton can take **5–15 minutes** to compile the FLA kernels. Allow extra time for the first iteration.
- Triton 3.2 works but issues a warning. The recommended version is 3.3.

---

## 2. Checkpoint workflow

```
Raw ViT     ┐
            ├─ (A) merge_ov2 → Merged HF model ─ (B) HF → MCore ─→ Training checkpoint
Qwen3.5 LLM ┘                         ▲                                    │
                                      └──── (C) MCore → HF after training ─┘
```

- Merged HF model at `/models/llava_onevision2_5_4b_p16m3`
- MCore checkpoints for tensor parallelism (TP) of 1, 2, or 4 at `.../llava_onevision2_5_4b_p16m3_mcore_tp{1,2,4}pp1`

---

## 3. Convert Hugging Face weights to Megatron-Core (B)

From the repository root, run [`convert_4b_ov25_hf_to_mcore.sh`](examples/llava_onevision2_5/convert/convert_4b_ov25_hf_to_mcore.sh) inside the container.

```bash
# Usage  bash convert_4b_ov25_hf_to_mcore.sh <LOAD_HF>  <SAVE_MCORE>  [TP]  [PP]

# Example with TP=1
export AIAK_TRAINING_PATH="$PWD"
bash examples/llava_onevision2_5/convert/convert_4b_ov25_hf_to_mcore.sh \
  /models/llava_onevision2_5_4b_p16m3 \
  /models/llava_onevision2_5_4b_p16m3_mcore_tp1pp1  1  1
```

Set `LOAD_HF` to the merged HF model and `SAVE_MCORE` to the output directory. Choose `TP` of 1, 2, or 4 and set pipeline parallelism (`PP`) to 1.

### Converting and merging the four components

Paths beginning with `custom/` are relative to `tools/convert_checkpoint/`.

| Component | Converter | Details |
|---|---|---|
| **Language model (Qwen3.5)** | `custom/llava_onevision2/qwen3_5_hf_to_mcore.py` | Replaces the generic `model.py` and `qwen3.json` path. For 4B, the script passes `--num_layers=32 --full_attention_interval=4 --tensor_model_parallel_size=$TP`. |
| ViT | `tools/convert_checkpoint/model.py` | Uses the Qwen3-4B converter because both models share the p16/merge3 ViT. |
| Adapter | `custom/llava_onevision2/adapter.py` | Uses the existing adapter converter. |
| Vision patch | `custom/llava_onevision2/vision_patch.py` | Uses the existing patch converter. |
| **Merge** | `custom/llava_onevision2/merge_megatron.py` | Combines the four `release/` directories into one MCore checkpoint. The wrapper writes `release` to `latest_checkpointed_iteration.txt`. |

### Qwen3.5 language model layout

The linear attention projections `in_proj_qkvz` and `in_proj_ba` interleave weights by head group. The converter rearranges the Q, K, V, and Z weights by group and transposes the SwiGLU `fc1` weights before splitting them across TP ranks. With head parallelism and `TP >= 2`, linear attention also requires sharding the key and value heads across ranks. The dedicated converter builds on the validated weight mappings in `aiak_training_llm/models/qwen3_5/hf_convert.py`.

---

## 4. Export Megatron-Core checkpoints to Hugging Face (C)

Use [`convert_4b_ov25_mcore_to_hf.sh`](examples/llava_onevision2_5/convert/convert_4b_ov25_mcore_to_hf.sh) to export a trained model.

```bash
# Usage  bash convert_4b_ov25_mcore_to_hf.sh <LOAD_MCORE>  <SAVE_HF>  [TP]  [PP]  [REFERENCE]

# Export a TP1 training checkpoint to HF
export AIAK_TRAINING_PATH="$PWD"
bash examples/llava_onevision2_5/convert/convert_4b_ov25_mcore_to_hf.sh \
  ./checkpoints/ov25_stage_vit_adapter_packed_muon/iter_0002000 \
  /models/ov25_stage_vit_adapter_from_mcore  1  1
```

- `LOAD_MCORE` accepts a checkpoint root containing `release/`, a directory containing `mp_rank_*`, or a training checkpoint such as `iter_XXXXXXX/`.
- `SAVE_HF` is the HF output directory.
- `REFERENCE` supplies the HF configuration, modeling code, processor, and tokenizer. For 4B, it defaults to `/models/llava_onevision2_5_4b_p16m3`. The standard export regenerates only the weights and copies the remaining files from the reference model.

### Export steps

- `qwen3_5_mcore_to_hf.py` handles the language model. The ViT, adapter, and vision patch use the standard reverse converters. `merge_huggingface.py` combines the components into a single `LlavaOnevision2ForConditionalGeneration` model.
- **Missing Megatron `args`** can occur when exporting an HF-to-MCore conversion before training. The ViT converter (`model.py`) requires `args`. Training checkpoints include them, but the forward language converter omits them. If they are missing, the wrapper runs a temporary HF-to-MCore vision conversion on the reference model to generate `args`. It then uses `qwen3_5_inject_args.py` to inject them into a working copy, leaving the source checkpoint untouched.

### Round-trip validation

The `HF → MCore → HF` round trip produced **bitwise-identical weights**. The full-model forward outputs had a cosine similarity of 0.9999997.

---

## 5. Assemble the merged HF model with `merge_ov2` (A, optional)

To rebuild the merged HF model, set `RAW_VIT`, `QWEN_LLM`, and `PROCESSOR` to the paths of the vision encoder, Qwen3.5 language model, and OV2.5 processor.

```bash
python -m transformers_impl.merge_ov2 merge \
  --variant dense \
  --vit   "${RAW_VIT:?Set RAW_VIT}" \
  --llm   "${QWEN_LLM:?Set QWEN_LLM}" \
  --processor "${PROCESSOR:?Set PROCESSOR}" \
  --spatial-merge-size 3 --target-dtype bf16 \
  --out   /models/llava_onevision2_5_4b_p16m3
```

Use **`--spatial-merge-size 3`** for p16m3. Keep all 48 SSM parameters (`A_log` and the linear attention `norm` weights) in **FP32** after merging. The remaining weights use BF16.

---

## 6. Training demos

The launch scripts default to **one node** (`localhost`) with eight GPUs, or one GPU for smoke tests. For multi-node training, set `LIST_IP="ip1 ip2 ..."` in the staged training scripts or set `NNODES`, `NODE_RANK`, and `MASTER_ADDR` for the 9B and 35B-A3B quick starts.

| Script | Model | Default single-node configuration |
|---|---|---|
| `examples/llava_onevision2_5/quick_start/quick_start_ov25.sh` | **4B** (`llava-onevision2_5-4b`) | Full SFT on 8 GPUs with streaming support and SBFL (`TP4 PP1 DP2`, `--gdn-head-parallel`, Muon) |
| `examples/llava_onevision2_5/quick_start/quick_start_ov25_9b.sh` | **9B** (`llava-onevision2_5-9b`) | Full SFT on 8 GPUs with streaming support and SBFL (`TP4 PP1 DP2`, `VISION_RECOMPUTE=1`, `--gdn-head-parallel`, Muon) |
| `examples/llava_onevision2_5/quick_start/quick_start_ov25_35b_a3b.sh` | **35B-A3B** (`llava-onevision2_5-35b-a3b`) | Stage 3 MoE SFT on 8 GPUs (`TP1 EP8 DP8`, top 8 of 256 experts per token, Muon, 102K packed sequences) |
| `examples/llava_onevision2_5/quick_start/ov25_stage_1_alignment_adapter_only.sh` | **4B** | Stage 0 alignment with unpacked data, adapter only, Adam, TP1, 32K sequences, GBS 256 |
| `examples/llava_onevision2_5/quick_start/ov25_stage_vit_adapter_packed_muon.sh` | **4B** | Stage 1 continued training on packed data with Muon, `adapter vision_model`, TP1, GBS 8 |
| `examples/llava_onevision2_5/quick_start/ov25_packed64k_tp4_sp.sh` | **4B** | TP4 with sequence parallelism (SP), 64K packed sequences, GBS 4 |
| `examples/llava_onevision2_5/quick_start/ov25_2b_stage_1_alignment_adapter_only.sh` | **2B** (`llava-onevision2_5-2b`) | Stage 0 alignment on `localhost` |
| `examples/llava_onevision2_5/quick_start/ov25_2b_stage_vit_adapter_packed_muon.sh` | **2B** | Stage 1 training on `localhost` with packed data, Muon, GBS 8 |
| `examples/llava_onevision2_5/quick_start/smoke_stage1_ov25_1gpu.sh` / `smoke_stage1_ov25_packed_1gpu.sh` | **4B** | Five-step smoke tests on one GPU with unpacked or packed data |

Run the examples inside the container. Choose the command that matches your model and training setup.

```bash
# Full fine-tuning with streaming support for 4B or 9B on 8 GPUs (TP4 PP1 DP2)
bash examples/llava_onevision2_5/quick_start/quick_start_ov25.sh
bash examples/llava_onevision2_5/quick_start/quick_start_ov25_9b.sh

# Enable OV2.5 acceleration on Blackwell (see docs/faster_training_ov25.md for OV_2_5_PRESET and OV_2_5_OPT_*)
OV_2_5_PRESET=ov25_4b bash examples/llava_onevision2_5/quick_start/quick_start_ov25.sh 4 1 131072 1 4
OV_2_5_PRESET=ov25_35b_a3b bash examples/llava_onevision2_5/quick_start/quick_start_ov25_35b_a3b.sh

# For multi-node training, list the hosts with the master node first
LIST_IP="ip1 ip2 ..." bash examples/llava_onevision2_5/quick_start/ov25_stage_vit_adapter_packed_muon.sh
```

> **9B conversion and memory requirements**
>
> Both `convert_4b_ov25_hf_to_mcore.sh` and `convert_4b_ov25_mcore_to_hf.sh` support **9B**. They handle its 32 layers and preserve the untied `lm_head`. Before training with `--gdn-head-parallel`, run `qwen3_5_gdn_head_tp.py shard` as shown in the [training guide](README.md#training). The export wrapper runs `unshard` automatically when it detects a head-parallel checkpoint.
>
> Long sequences on 80 GB GPUs require `VISION_RECOMPUTE=1`, the default in `quick_start_ov25_9b.sh`. With `num_query_groups=4`, the maximum TP size is 4.

The scripts already set the following Qwen3.5 options for the 4B model.

```
--model-name llava-onevision2_5-4b
--linear-key-head-dim 128 --linear-value-head-dim 128
--linear-num-key-heads 16 --linear-num-value-heads 32
--linear-conv-kernel-dim 4 --full-attention-interval 4
--mrope-section 11 11 10 --mrope-interleaved --partial-rotary-factor 0.25
--vision-frame-windows-size 1
--cross-entropy-loss-fusion          # Reduces TP1 memory use with a vocabulary of 248,320 tokens
--hf-tokenizer-path /models/llava_onevision2_5_processor
```

---

## 7. Training and conversion pitfalls

1. **Vision token IDs.** Qwen3.5 uses `248056` for images, `248057` for video, `248053` for the vision start token, and `248054` for the end token. Hardcoding the Qwen3 image ID `151655` causes the model to miss images, leaving the adapter without gradients (`grad norm=0`). The model provider and `get_batch` select IDs based on `language_model_type`.
2. **Packed M-RoPE.** The scripts enable `MROPE_PACKED_FIX=1` by default to match Qwen3.5. Temporal positions count sampled frames from zero in steps of one (`arange × 1`). The data supplies elapsed time through text timestamps such as `<X.X seconds>`.

   `get_rope_index_packed` reads `patch_position.npy` through the forward pass. The encoder arranges patches in blocks. Each merged token gets coordinates `(t, h//merge, w//merge)`. Within each image or video, `t` is the dense rank of the source frame index, so frames `0/30/60` become `0/1/2`. The spatial coordinates use the merged grid. All tokens for the same image or video share a base position, and text positions advance sequentially.

   The code checks that the total patch count divided by nine equals the number of `image_pad` tokens. If `patch_positions` is missing, it derives positions by expanding the grid.

3. **Resetting the step counter.** Use `--finetune` to load only the weights and start the new stage at iteration 0 with a fresh optimizer and learning rate schedule. Using only `--no-load-optim --no-load-rng` preserves the iteration count from the previous stage.
4. **Matching TP sizes.** The MCore checkpoint passed to `--load` must use the same TP size as the training run. The scripts add `--sequence-parallel` automatically when `TP > 1`.
5. **SSM precision.** Keep all 48 SSM parameters in FP32 throughout merging and conversion.
6. **Multi-node NCCL.** Use the same `26.07` image on every node. Let NCCL detect the network automatically and avoid forcing InfiniBand. The scripts leave the NCCL environment variables unset.
7. **Reusing packed data.** `offline_packing` stores raw text and images. The loader tokenizes them at runtime, so you can switch to the Qwen3.5 tokenizer without repacking.

---

## 8. Repository layout

```
aiak_training_llm/models/qwen3_5/            # Qwen3.5 MCore backbone
  gated_deltanet.py       Linear attention with FLA delta recurrence
  gated_attention.py      Full attention with an output gate
  rmsnorm.py              Qwen3.5 RMSNorm
  qwen3_5_rope.py         M-RoPE (3D, interleaved, partial)
  qwen3_5_layer_spec.py   Builds the hybrid stack using full_attention_interval
  hf_convert.py           HF ↔ MCore weight mappings used by the converters
aiak_training_llm/models/llava_onevision2/
  llava_onevision2_config.py    Model definitions for llava_onevision2_5_{2b,4b,9b,27b,35b_a3b}()
  llava_onevision2_model.py     get_rope_index / get_rope_index_packed
  llava_onevision2_provider.py  Model construction and vision token IDs
tools/convert_checkpoint/custom/llava_onevision2/
  qwen3_5_hf_to_mcore.py / qwen3_5_mcore_to_hf.py / qwen3_5_gdn_head_tp.py / qwen3_5_inject_args.py
examples/llava_onevision2_5/convert/        # Conversion wrappers (sections 3 and 4)
examples/llava_onevision2_5/quick_start/    # Training demos (section 6)
```

---
*This guide follows the code and scripts in this repository.*
