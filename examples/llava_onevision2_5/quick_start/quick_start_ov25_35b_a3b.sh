#!/bin/bash
# =============================================================================
# LLaVA-OneVision-2.5 / 35B-A3B (MoE) / stage-3 SFT entry point
#
# Production-aligned stage-3 SFT configuration for llava-onevision2_5-35b-a3b
# (Qwen3.5-35B-A3B MoE: 40 layers, 10x [3 GDN + 1 full attn], 256 experts,
# top-8, Muon, packed 102,400-token rows, TP=1 EP=8 by default to match
# examples/llava_onevision2_5/convert/convert_35b_a3b_ov25_hf_to_mcore.sh).
#
# Baseline (no opt-in switches):
#   bash examples/llava_onevision2_5/quick_start/quick_start_ov25_35b_a3b.sh
#
# Accelerated (Blackwell 8x B200 preset, docs/faster_training_ov25.md):
#   OV_2_5_PRESET=ov25_35b_a3b \
#     bash examples/llava_onevision2_5/quick_start/quick_start_ov25_35b_a3b.sh
#
# Override paths via BUNDLE_DIR / DATA_PATH / TOKENIZER_PATH / CHECKPOINT_PATH
# (set CHECKPOINT_PATH=random for smoke tests; DRY_RUN=1 prints the command).
# =============================================================================

# --- Qwen3.5-35B-A3B facts used by the pre-flight checks ---------------------
NUM_LAYERS=40                          # 10 x (3 GDN + 1 full attention)
NUM_KV_HEADS=2                         # caps TP at 2
NUM_EXPERTS=256

# --- optional OV2.5 speed-up preset (docs/faster_training_ov25.md) -----------
# Unset = baseline switches only. OV_2_5_PRESET=<name> loads presets/<name>.json
# (or a JSON file path) and exports its "environment" entries; explicit exports win.
PRESET_SUFFIX=
if [ -n "${OV_2_5_PRESET:-}" ]; then
    PRESET_FILE="$OV_2_5_PRESET"
    [ -f "$PRESET_FILE" ] || PRESET_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/presets/${OV_2_5_PRESET}.json"
    [ -f "$PRESET_FILE" ] || { echo "OV_2_5_PRESET=${OV_2_5_PRESET}: no such preset" >&2; exit 1; }
    PRESET_EXPORTS="$(python3 -c 'import json, os, shlex, sys
p = json.load(open(sys.argv[1]))
for k in p.get("quick_start", {}):
    sys.exit("presets with a quick_start section are not supported here: set " + k + " yourself")
for k, v in p["environment"].items():
    if k in os.environ:  # an explicit export (also an empty one) wins over the preset
        continue
    print(f"export {k}={shlex.quote(str(v))}")' "$PRESET_FILE")" || exit 1
    eval "$PRESET_EXPORTS"
    PRESET_SUFFIX="_$(basename "$PRESET_FILE" .json)"
    echo "OV_2_5_PRESET: ${PRESET_FILE}"
fi
SPEED_ITERS="${SPEED_ITERS:-}"         # exit after n iterations, write no checkpoint
[[ -z "$SPEED_ITERS" || "$SPEED_ITERS" =~ ^[1-9][0-9]*$ ]] || { echo "Error: SPEED_ITERS must be a positive integer"; exit 1; }
DRY_RUN="${DRY_RUN:-0}"

# --- topology ----------------------------------------------------------------
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-26000}"
WORLD_SIZE=$((NNODES * GPUS_PER_NODE))

TP="${TP:-1}"                          # matches convert_35b_a3b_ov25_hf_to_mcore.sh and B200 production
EP="${EP:-8}"
ETP=1
PP=1
SEQ_LEN="${SEQ_LEN:-102400}"
DP_SIZE=$((WORLD_SIZE / TP / PP))
GBS="${GBS:-$DP_SIZE}"                 # 1 packed bin per DP rank per step
MBS=1                                  # packed training requires MBS=1

TOTAL_BINS="${TOTAL_BINS:-1275120}"
EPOCHS="${EPOCHS:-1}"
NSTEP=$(( (TOTAL_BINS * EPOCHS + GBS - 1) / GBS ))
WARMUP=$(( (NSTEP * 2 + 999) / 1000 ))

BUNDLE_DIR="${BUNDLE_DIR:-./ov25_35b_a3b_quickstart}"
DATA_PATH="${DATA_PATH:-${BUNDLE_DIR}/dataset.yaml}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${BUNDLE_DIR}/tokenizer}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${BUNDLE_DIR}/llava_onevision2_5_35b_a3b_mcore_tp${TP}pp${PP}ep${EP}}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/ov25_35b_a3b_tp${TP}ep${EP}${PRESET_SUFFIX}${SPEED_ITERS:+_speed}}"
MODEL_NAME="${MODEL_NAME:-llava-onevision2_5-35b-a3b}"
SAVE_INTERVAL="${SAVE_INTERVAL:-500}"
ADAM_EPS="${ADAM_EPS:-1e-8}"

AIAK_TRAINING_PATH="${AIAK_TRAINING_PATH:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
AIAK_MAGATRON_PATH="${AIAK_MAGATRON_PATH:-${AIAK_TRAINING_PATH%/}/aiak_megatron}"

RECOMPUTE="${RECOMPUTE:-full}"
VISION_DP_BALANCE="${VISION_DP_BALANCE:-0}"
NUM_WORKERS="${NUM_WORKERS:-2}"

# --- environment: production gates -------------------------------------------
export OFFLINE_PACKING_BMR=1           # per-sub-sample encoding of packed bins
export OFFLINE_PACKED_DATA=1           # real cu_lengths -> THD attention within each sub-sample
export MROPE_PACKED_FIX=1              # per-token M-RoPE over the packed row
export DUMMY_VISION=1                  # text-only bins still run a minimal ViT pass
export QWEN3_5_SHARED_EXPERT_GATE=1    # sigmoid-gated shared expert
export CE_SEQ_CHUNKS="${CE_SEQ_CHUNKS:-8}"
export CE_CHUNK_RECOMPUTE="${CE_CHUNK_RECOMPUTE:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export ENERGON_LEAKFIX=1
export MALLOC_ARENA_MAX=2
export MALLOC_TRIM_THRESHOLD_=134217728
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_DUMP_ON_TIMEOUT=1 TORCH_NCCL_TRACE_BUFFER_SIZE=2000
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1

# --- pre-flight --------------------------------------------------------------
die() { echo "Error: $*" >&2; exit 1; }
for v in TP EP SEQ_LEN GBS TOTAL_BINS EPOCHS GPUS_PER_NODE NNODES SAVE_INTERVAL; do
    [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || die "$v must be a positive integer, got '${!v}'"
done
[[ "$NUM_WORKERS" =~ ^[0-9]+$ ]] || die "NUM_WORKERS must be a non-negative integer, got '$NUM_WORKERS'"
(( TP <= NUM_KV_HEADS && NUM_KV_HEADS % TP == 0 )) || die "TP=${TP}: the ${NUM_KV_HEADS} KV heads allow TP 1 or 2"
(( WORLD_SIZE % (TP * PP) == 0 )) || die "WORLD_SIZE=${WORLD_SIZE} is not a multiple of TP*PP=$((TP * PP))"
(( NUM_EXPERTS % EP == 0 )) || die "${NUM_EXPERTS} experts % EP=${EP} != 0"
(( WORLD_SIZE % (PP * EP * ETP) == 0 )) || die "EP=${EP} must divide WORLD_SIZE=${WORLD_SIZE}"
(( GBS % DP_SIZE == 0 )) || die "GBS=${GBS} must be a multiple of DP=${DP_SIZE}"
[[ "$VISION_DP_BALANCE" == 0 || "$VISION_DP_BALANCE" == 1 ]] || die "VISION_DP_BALANCE must be 0 or 1"
[[ "$CE_CHUNK_RECOMPUTE" == 0 || "$CE_CHUNK_RECOMPUTE" == 1 ]] || die "CE_CHUNK_RECOMPUTE must be 0 or 1"
python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "$ADAM_EPS" 2>/dev/null \
    || die "ADAM_EPS must be a positive number, got '$ADAM_EPS'"
EDP_SIZE=$((WORLD_SIZE / (PP * EP * ETP)))
if [[ "$DRY_RUN" != 1 ]]; then
    [ -f "$DATA_PATH" ] || die "data $DATA_PATH not found (set DATA_PATH)"
    [ -d "$TOKENIZER_PATH" ] || die "tokenizer $TOKENIZER_PATH not found (set TOKENIZER_PATH)"
    if [[ "$CHECKPOINT_PATH" != random ]]; then
        [ -f "$CHECKPOINT_PATH/latest_checkpointed_iteration.txt" ] \
            || die "checkpoint $CHECKPOINT_PATH not found (TP${TP} EP${EP} layout; or CHECKPOINT_PATH=random)"
    fi
fi

SAVE_CKPT_PATH="$OUTPUT_DIR/$(basename "$0" .sh)"
TENSORBOARD_PATH="${SAVE_CKPT_PATH}/tensorboard"

DISTRIBUTED_ARGS=(
    --nproc_per_node "$GPUS_PER_NODE"
    --nnodes "$NNODES"
    --node_rank "$NODE_RANK"
    --master_addr "$MASTER_ADDR"
    --master_port "$MASTER_PORT"
)

MODEL_ARGS=( --model-name "${MODEL_NAME}" --vision-frame-windows-size 1 )

MOE_ARGS=(
    --moe-router-topk 8
    --moe-shared-expert-intermediate-size 512
    --moe-grouped-gemm
    --moe-token-dispatcher-type alltoall
    --moe-router-load-balancing-type aux_loss
    --moe-aux-loss-coeff 0.001
    --moe-router-dtype fp32
)

DATA_ARGS=(
    --tokenizer-type HFTokenizer
    --hf-tokenizer-path "$TOKENIZER_PATH"
    --data-path "$DATA_PATH"
    --dataloader-type external
    --split 100,0,0
    --num-workers "$NUM_WORKERS"
    --chat-template qwen2-vl
    --length-sort-pool-size 0
)

RECOMPUTE_ARGS=()
case "$RECOMPUTE" in
  full)    RECOMPUTE_ARGS=( --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 );;
  none)    RECOMPUTE_ARGS=();;
  *)       die "RECOMPUTE must be full or none";;
esac

if [[ -f "$SAVE_CKPT_PATH/latest_checkpointed_iteration.txt" && -z "$SPEED_ITERS" ]]; then
    LOAD_ARGS=( --load "$SAVE_CKPT_PATH" )
elif [[ "$CHECKPOINT_PATH" == random ]]; then
    LOAD_ARGS=()
else
    LOAD_ARGS=( --finetune --load "$CHECKPOINT_PATH" --no-load-optim --no-load-rng )
fi

if [ -n "$SPEED_ITERS" ]; then
    SAVE_ARGS=( --exit-interval "${SPEED_ITERS}" )
else
    SAVE_ARGS=( --save "$SAVE_CKPT_PATH" --save-interval "${SAVE_INTERVAL}" )
fi

TRAINING_ARGS=(
    --training-phase sft
    --trainable-modules adapter vision_model language_model
    --seq-length "${SEQ_LEN}"
    --max-position-embeddings "${SEQ_LEN}"
    --micro-batch-size "${MBS}"
    --global-batch-size "${GBS}"
    --train-iters "$NSTEP"
    --lr-decay-iters "$NSTEP"
    --lr-warmup-iters "$WARMUP"
    --lr-decay-style cosine
    --optimizer muon
    --lr 2e-05
    --min-lr 1e-06
    --weight-decay 0.0
    --adam-beta1 0.9
    --adam-beta2 0.99
    --adam-eps "${ADAM_EPS}"
    --clip-grad 1.0
    --muon-matched-adamw-rms 0.2
    --muon-momentum 0.95
    --muon-ns-steps 5
    --norm-epsilon 1e-06
    --init-method-std 0.02
    --initial-loss-scale 65536.0
    --bf16
    --cross-entropy-loss-fusion
    --eval-iters 0
    "${LOAD_ARGS[@]}"
    "${SAVE_ARGS[@]}"
    --ckpt-format torch
    --dataloader-save "${SAVE_CKPT_PATH}/dataloader"
    --manual-gc
    --manual-gc-interval 100
)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size "${TP}"
    --pipeline-model-parallel-size "${PP}"
    --context-parallel-size 1
    --expert-model-parallel-size "${EP}"
    --expert-tensor-parallel-size "${ETP}"
    --use-distributed-optimizer
    --distributed-backend nccl
    --distributed-timeout-minutes 120
    --attention-backend flash
)
(( TP > 1 )) && MODEL_PARALLEL_ARGS+=( --sequence-parallel --gdn-head-parallel )
if [[ "$VISION_DP_BALANCE" == 1 ]]; then
    MODEL_PARALLEL_ARGS+=( --vision-dp-balance )
else
    MODEL_PARALLEL_ARGS+=( --no-vision-dp-balance )
fi

LOGGING_ARGS=(
    --log-interval 1
    --tensorboard-dir "${TENSORBOARD_PATH}"
)
TIMING_LOG_LEVEL="${TIMING_LOG_LEVEL:-}"
[[ -z "$TIMING_LOG_LEVEL" || "$TIMING_LOG_LEVEL" =~ ^[012]$ ]] || die "TIMING_LOG_LEVEL must be 0, 1 or 2"
[[ -n "$TIMING_LOG_LEVEL" ]] && LOGGING_ARGS+=( --timing-log-level "$TIMING_LOG_LEVEL" )

echo "--- LLaVA-OneVision-2.5 35B-A3B stage 3 (${NNODES} node(s) x ${GPUS_PER_NODE}) ---"
echo "World ${WORLD_SIZE} | TP ${TP} | EP ${EP} | ETP ${ETP} | DP ${DP_SIZE} | expert-DP ${EDP_SIZE} | GBS ${GBS} ($((GBS / DP_SIZE)) bin/rank) | seq ${SEQ_LEN}"
echo "schedule: ${NSTEP} steps for ${TOTAL_BINS} bins x ${EPOCHS} epoch, warmup ${WARMUP} | recompute ${RECOMPUTE} | CE ${OV_2_5_OPT_CE_SEQ_CHUNKS:-$CE_SEQ_CHUNKS} chunks (recompute ${CE_CHUNK_RECOMPUTE}) | vision DP balance ${VISION_DP_BALANCE}"
echo "DATA ${DATA_PATH} | TOKENIZER ${TOKENIZER_PATH} | CHECKPOINT ${CHECKPOINT_PATH}"
echo "SWITCHES: $(env | grep -E '^OV_2_5_OPT_[A-Z0-9_]*=' | sort | tr '\n' ' ')"
[ -n "$SPEED_ITERS" ] && echo "SPEED TEST: exit after ${SPEED_ITERS} iterations, no checkpoint"

CMD=( torchrun "${DISTRIBUTED_ARGS[@]}" "$AIAK_TRAINING_PATH/aiak_training_llm/train.py"
      "${MODEL_ARGS[@]}" "${MOE_ARGS[@]}" "${DATA_ARGS[@]}" "${TRAINING_ARGS[@]}"
      "${MODEL_PARALLEL_ARGS[@]}" ${RECOMPUTE_ARGS[@]:+"${RECOMPUTE_ARGS[@]}"} "${LOGGING_ARGS[@]}" )
export PYTHONPATH="$AIAK_MAGATRON_PATH:$AIAK_TRAINING_PATH${KEEP_PYTHONPATH:+${PYTHONPATH:+:$PYTHONPATH}}"

if [[ "$DRY_RUN" == 1 ]]; then
    echo "ENV: $(env | grep -E '^(OFFLINE_|MROPE_|DUMMY_VISION|QWEN3_5_|CE_|CUDA_DEVICE|PYTORCH_CUDA|NCCL_|TORCH_NCCL_|OMP_|ENERGON_|MALLOC_|PYTHONNOUSERSITE|PYTHONUNBUFFERED|OV_2_5_OPT_)' | sort | tr '\n' ' ')"
    printf '%q ' "${CMD[@]}"; echo
    exit 0
fi

mkdir -p "$SAVE_CKPT_PATH" "$TENSORBOARD_PATH" "$SAVE_CKPT_PATH/dataloader"
cp "$0" "${SAVE_CKPT_PATH}/$(basename "$0")"
logfile="${SAVE_CKPT_PATH}/run_$(date +%Y%m%d_%H%M%S)_node${NODE_RANK}_tp${TP}ep${EP}_dp${DP_SIZE}_gbs${GBS}${SPEED_ITERS:+_speed${SPEED_ITERS}}.log"
set -o pipefail
"${CMD[@]}" 2>&1 | tee "$logfile"
