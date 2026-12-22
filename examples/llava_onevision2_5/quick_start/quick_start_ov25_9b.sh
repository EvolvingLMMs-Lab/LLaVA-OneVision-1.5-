#!/bin/bash
# =============================================================================
# LLaVA-OneVision-2.5 / 9B / single-node QuickStart Demo
#
# Single-node 8-GPU demo entry point for LLaVA-OneVision-2.5-9B (Qwen3.5-9B
# hybrid LLM + OneVision-Encoder p16/merge3 ViT). Mirrors the production 9B
# SFT / streaming recipe (TP=4, PP=1, DP=2, sequence-parallel, GDN head
# parallel, Muon, SBFL) with a small local demo bundle.
#
# Run bare (8 GPUs, TP4 PP1 DP2, GBS=4):
#     bash examples/llava_onevision2_5/quick_start/quick_start_ov25_9b.sh
#
# Positional args (same order as quick_start_ov25.sh):
#     TP PP SEQ_LEN MBS GBS EPOCHS       defaults: 4 1 16384 1 4 1
#
# -----------------------------------------------------------------------------
# 9B-SPECIFIC NOTES (vs 4B quick_start_ov25.sh)
# -----------------------------------------------------------------------------
# 1. Architecture: llava-onevision2_5-9b (32 layers, hidden 4096, ffn 12288,
#    16 attn heads / 4 KV groups, GDN 16 key / 32 value heads, head_dim 128,
#    UNTIED embeddings & lm_head). Because num_query_groups=4, max TP is 4.
# 2. Memory on 80 GB GPUs: 9B uses ~24 GB more than 4B at long sequences, so
#    VISION_RECOMPUTE=1 is enabled by default (turning it off OOMs at 131072).
# 3. Demo bundle preparation from HuggingFace (2-step CPU conversion):
#      # (a) Download HF model & quickstart packed data
#      huggingface-cli download lmms-lab-encoder/LLaVA-OneVision-2.5-9B-Instruct \
#          --local-dir ./ov25_quickstart_9b/llava_onevision2_5_9b_hf
#      huggingface-cli download --repo-type dataset lmms-lab-encoder/ov2_quickstart \
#          --local-dir ./ov25_quickstart_9b
#
#      # (b) Convert HF -> mcore TP4 PP1, then shard GDN weights head-parallel
#      bash examples/llava_onevision2_5/convert/convert_4b_ov25_hf_to_mcore.sh \
#          ./ov25_quickstart_9b/llava_onevision2_5_9b_hf \
#          ./ov25_quickstart_9b/llava_onevision2_5_9b_mcore_tp4pp1_raw 4 1
#      PYTHONPATH=aiak_megatron:. python \
#          tools/convert_checkpoint/custom/llava_onevision2/qwen3_5_gdn_head_tp.py shard \
#          --src ./ov25_quickstart_9b/llava_onevision2_5_9b_mcore_tp4pp1_raw \
#          --dst ./ov25_quickstart_9b/llava_onevision2_5_9b_mcore_tp4pp1
#
#    To exercise the production 110k/128k regime, point DATA_PATH at a 110k
#    pack and run:
#        bash examples/llava_onevision2_5/quick_start/quick_start_ov25_9b.sh 4 1 131072 1 4
# =============================================================================
set -o pipefail

TP="${1:-4}"
PP="${2:-1}"
SEQ_LEN="${3:-16384}"
MBS="${4:-1}"
GBS="${5:-4}"
EPOCHS="${6:-1}"

# Optional OV2.5 speed-up preset (docs/faster_training_ov25.md; ov25_4b shares the same
# architecture/parallelism layout as 9B, though 9B has not been benchmarked on GPU yet):
#   OV_2_5_PRESET=ov25_4b bash examples/llava_onevision2_5/quick_start/quick_start_ov25_9b.sh 4 1 131072 1 4
# Unset = baseline behavior unchanged. Explicit exports override preset entries.
if [ -n "${OV_2_5_PRESET:-}" ]; then
    PRESET_FILE="$OV_2_5_PRESET"
    [ -f "$PRESET_FILE" ] || PRESET_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/presets/${OV_2_5_PRESET}.json"
    [ -f "$PRESET_FILE" ] || { echo "OV_2_5_PRESET=${OV_2_5_PRESET}: no such preset" >&2; exit 1; }
    PRESET_EXPORTS="$(python3 -c 'import json, os, shlex, sys
p = json.load(open(sys.argv[1]))
for k, v in p["environment"].items():
    if k in os.environ:
        continue
    print(f"export {k}={shlex.quote(str(v))}")' "$PRESET_FILE")" || exit 1
    eval "$PRESET_EXPORTS"
    echo "OV_2_5_PRESET: ${PRESET_FILE}"
fi

BUNDLE_DIR="${BUNDLE_DIR:-./ov25_quickstart_9b}"
DATA_PATH="${DATA_PATH:-${BUNDLE_DIR}/packed_mixed_sft_cap_v30s/dataset.yaml}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${BUNDLE_DIR}/llava_onevision2_5_9b_hf}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${BUNDLE_DIR}/llava_onevision2_5_9b_mcore_tp${TP}pp${PP}}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/quick_start_9b_ov25}"

AIAK_TRAINING_PATH="${AIAK_TRAINING_PATH:-/workspace/LLaVA-OneVision-2.5}"
AIAK_MAGATRON_PATH="${AIAK_MAGATRON_PATH:-${AIAK_TRAINING_PATH%/}/aiak_megatron}"
PYSHIM_PATH="${PYSHIM_PATH:-${AIAK_TRAINING_PATH%/}/pyshim}"

TRAINABLE="${TRAINABLE:-language_model adapter vision_model}"   # full model
RECOMPUTE="${RECOMPUTE:-full}"

TOTAL_BINS="${TOTAL_BINS:-$(python3 -c "
import os, sys, yaml
mp = sys.argv[1]
root = os.path.dirname(os.path.abspath(mp))
total = 0
for ds in yaml.safe_load(open(mp))['splits']['train']['datasets']:
    info = os.path.join(root, ds['path'], '.nv-meta', '.info.yaml')
    if not os.path.exists(info):
        info = os.path.join(ds['path'], '.nv-meta', '.info.yaml')
    have = sum(yaml.safe_load(open(info))['shard_counts'].values())
    total += min(int(ds['weight']), have)
print(total)
" "$DATA_PATH" 2>/dev/null)}"
[ -n "$TOTAL_BINS" ] || { echo "Error: cannot count bins from $DATA_PATH (set TOTAL_BINS to override)."; exit 1; }
NSTEP="${NSTEP:-$(( (TOTAL_BINS * EPOCHS + GBS - 1) / GBS ))}"

# --- environment gates -------------------------------------------------------
export OFFLINE_PACKING_BMR=1
export OFFLINE_PACKED_DATA=1
export MROPE_PACKED_FIX=1                  # per-token M-RoPE over the packed row

# Memory gates (9B requires VISION_RECOMPUTE=1 on 80 GB GPUs at long sequences)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.85
export CUDA_MEMORY_FRACTION=0.94
export CUDA_DEVICE_MAX_CONNECTIONS=1
export CE_SEQ_CHUNKS=32
export VISION_CHUNK_PATCHES=2500
export VISION_RECOMPUTE="${VISION_RECOMPUTE:-1}"
export MUON_DIST_GRAM=1
export ENERGON_LEAKFIX=1
export ENERGON_PREFETCH_FACTOR=1
export MALLOC_ARENA_MAX=2
export MALLOC_TRIM_THRESHOLD_=134217728

GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-26000}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"

WORLD_SIZE=$((NNODES * GPUS_PER_NODE))
DP_SIZE=$((WORLD_SIZE / TP / PP))
(( WORLD_SIZE % (TP * PP) == 0 )) || { echo "Error: WORLD_SIZE=${WORLD_SIZE} % (TP*PP)=$((TP * PP)) != 0"; exit 1; }
(( GBS % DP_SIZE == 0 )) || { echo "Error: GBS=${GBS} % DP_SIZE=${DP_SIZE} != 0"; exit 1; }
(( MBS == 1 )) || { echo "Error: packed training requires MBS=1 (OFFLINE_PACKED_DATA)."; exit 1; }
[ -f "$CHECKPOINT_PATH/latest_checkpointed_iteration.txt" ] \
    || { echo "Error: init checkpoint $CHECKPOINT_PATH not found (see header for HF->mcore + GDN shard steps)."; exit 1; }
[ -d "$TOKENIZER_PATH" ] || { echo "Error: tokenizer $TOKENIZER_PATH not found."; exit 1; }

echo "--- LLaVA-OneVision-2.5 9B QuickStart Demo ---"
echo "World ${WORLD_SIZE} | TP ${TP} | PP ${PP} | DP ${DP_SIZE} | GBS ${GBS} | MBS ${MBS}"
echo "SEQ ${SEQ_LEN} | bins ${TOTAL_BINS} | epochs ${EPOCHS} | NSTEP ${NSTEP} | trainable=${TRAINABLE} | VISION_RECOMPUTE=${VISION_RECOMPUTE}"
echo "DATA       : ${DATA_PATH}"
echo "TOKENIZER  : ${TOKENIZER_PATH}"
echo "CHECKPOINT : ${CHECKPOINT_PATH}"

SAVE_CKPT_PATH="$OUTPUT_DIR/$(basename "$0" .sh)"
TENSORBOARD_PATH="${SAVE_CKPT_PATH}/tensorboard"
mkdir -p "$SAVE_CKPT_PATH" "$TENSORBOARD_PATH" "$SAVE_CKPT_PATH/dataloader"
cp -n "$0" "${SAVE_CKPT_PATH}/$(basename "$0")" 2>/dev/null || true

DISTRIBUTED_ARGS=(
    --nproc_per_node "$GPUS_PER_NODE"
    --nnodes "$NNODES"
    --node_rank "$NODE_RANK"
    --master_addr "$MASTER_ADDR"
    --master_port "$MASTER_PORT"
)

MODEL_ARGS=( --model-name llava-onevision2_5-9b )

# Qwen3.5-9B hybrid attention (32 layers: 8 full-attn + 24 GatedDeltaNet; untied lm_head)
QWEN3_5_ARGS=(
    --linear-key-head-dim 128
    --linear-value-head-dim 128
    --linear-num-key-heads 16
    --linear-num-value-heads 32
    --linear-conv-kernel-dim 4
    --full-attention-interval 4
    --mrope-section 11 11 10
    --mrope-interleaved
    --partial-rotary-factor 0.25
    --vision-frame-windows-size 1
)

DATA_ARGS=(
    --tokenizer-type HFTokenizer
    --hf-tokenizer-path "$TOKENIZER_PATH"
    --data-path "$DATA_PATH"
    --dataloader-type external
    --split 100,0,0
    --num-workers 4
    --chat-template qwen2-vl
    --streaming-loss-scope last-segment
    --state-token-focal-loss
    --state-token-focal-gamma 2.0
    --state-token-focal-captioning
    --state-token-response-alpha-max 5
)

RECOMPUTE_ARGS=()
case "$RECOMPUTE" in
  full)    RECOMPUTE_ARGS=( --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 );;
  block:*) RECOMPUTE_ARGS=( --recompute-granularity full --recompute-method block --recompute-num-layers "${RECOMPUTE#block:}" );;
  none)    RECOMPUTE_ARGS=();;
esac

if [[ -f "$SAVE_CKPT_PATH/latest_checkpointed_iteration.txt" ]]; then
    LOAD_ARGS=( --load "$SAVE_CKPT_PATH" )
else
    LOAD_ARGS=( --finetune --load "$CHECKPOINT_PATH" --no-load-optim --no-load-rng )
fi

TRAINING_ARGS=(
    --training-phase sft
    --trainable-modules ${TRAINABLE}
    --seq-length "${SEQ_LEN}"
    --max-position-embeddings "${SEQ_LEN}"
    --init-method-std 0.02
    --micro-batch-size "${MBS}"
    --global-batch-size "${GBS}"
    --lr 2.0e-5
    --min-lr 1.0e-6
    --clip-grad 1.0
    --weight-decay 0
    --optimizer muon
    --adam-beta1 0.9
    --adam-beta2 0.99
    --adam-eps 1e-05
    --muon-momentum 0.95
    --muon-ns-steps 5
    --muon-matched-adamw-rms 0.2
    --norm-epsilon 1e-6
    --train-iters "$NSTEP"
    --lr-decay-iters "$NSTEP"
    --lr-decay-style cosine
    --lr-warmup-fraction 0.002
    --initial-loss-scale 65536
    --bf16
    --cross-entropy-loss-fusion
    "${LOAD_ARGS[@]}"
    --save "$SAVE_CKPT_PATH"
    --save-interval 250
    --async-save
    --ckpt-format torch
    --dataloader-save "${SAVE_CKPT_PATH}/dataloader"
)

MODEL_PARALLEL_ARGS=(
    --attention-backend flash
    --pipeline-model-parallel-size "${PP}"
    --use-tp-pp-dp-mapping
    --tensor-model-parallel-size "${TP}"
    --use-distributed-optimizer
    --distributed-backend nccl
    --empty-unused-memory-level 1
    --distributed-timeout-minutes 120
)
if (( TP > 1 )); then
    MODEL_PARALLEL_ARGS+=( --sequence-parallel --gdn-head-parallel )
fi

LOGGING_ARGS=(
    --log-interval 1
    --tensorboard-dir "${TENSORBOARD_PATH}"
    --log-timers-to-tensorboard
    --timing-log-option all
)

if [ -n "${WANDB_API_KEY:-}" ]; then
    LOGGING_ARGS+=( --wandb-project "${WANDB_PROJECT}" --wandb-exp-name "${WANDB_NAME}" )
fi

TM=$(date "+%Y-%m-%d_%H:%M:%S")
logfile="${SAVE_CKPT_PATH}/run_${TM}_tp${TP}_pp${PP}_seq${SEQ_LEN}_gbs${GBS}_${NSTEP}steps.log"

PY_EXTRA=""
[ -d "$PYSHIM_PATH" ] && PY_EXTRA="${PYSHIM_PATH}:"

PYTHONPATH="${PY_EXTRA}${AIAK_MAGATRON_PATH}:${AIAK_TRAINING_PATH}:${PYTHONPATH:-}" \
    torchrun "${DISTRIBUTED_ARGS[@]}" \
    "$AIAK_TRAINING_PATH/aiak_training_llm/train.py" \
    "${MODEL_ARGS[@]}" \
    "${QWEN3_5_ARGS[@]}" \
    "${DATA_ARGS[@]}" \
    "${TRAINING_ARGS[@]}" \
    "${MODEL_PARALLEL_ARGS[@]}" \
    ${RECOMPUTE_ARGS[@]:+"${RECOMPUTE_ARGS[@]}"} \
    "${LOGGING_ARGS[@]}" \
    2>&1 | tee "$logfile"
