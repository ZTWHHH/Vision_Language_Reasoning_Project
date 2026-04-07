#!/usr/bin/env bash
set -euo pipefail

# -----------------------------
# Qwen2.5-VL-7B LoRA KTO (7 GPUs, excluding GPU 0)
# -----------------------------

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
DATA_FILE="${DATA_FILE:-/raid/ztw/data/VQA-VS/vqa_vs_kto_training.json}"
DATASET_DIR="${DATASET_DIR:-/raid/ztw/data/VQA-VS/lf_dataset_vqavs_kto}"
DATASET_NAME="${DATASET_NAME:-vqa_vs_kto_mllm}"
OUTPUT_DIR="${OUTPUT_DIR:-/raid/ztw/data/VQA-VS/saves/qwen2_5vl_7b/lora/kto}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2,3,4,5,6,7}"
export CUDA_VISIBLE_DEVICES
MASTER_PORT="${MASTER_PORT:-29511}"
export MASTER_PORT

PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
GRAD_ACC_STEPS="${GRAD_ACC_STEPS:-8}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1.0}"
SAVE_STEPS="${SAVE_STEPS:-200}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
PREF_LOSS="${PREF_LOSS:-kto_pair}"

if [[ ! -f "${DATA_FILE}" ]]; then
  echo "ERROR: data file not found: ${DATA_FILE}" >&2
  exit 1
fi

mkdir -p "${DATASET_DIR}"

# Ensure dataset file exists in dataset_dir with expected file name.
if [[ "${DATA_FILE}" != "${DATASET_DIR}/vqa_vs_kto_training.json" ]]; then
  cp -f "${DATA_FILE}" "${DATASET_DIR}/vqa_vs_kto_training.json"
fi

cat > "${DATASET_DIR}/dataset_info.json" <<EOF
{
  "${DATASET_NAME}": {
    "file_name": "vqa_vs_kto_training.json",
    "formatting": "sharegpt",
    "columns": {
      "messages": "messages",
      "images": "images",
      "kto_tag": "label"
    },
    "tags": {
      "role_tag": "role",
      "content_tag": "content",
      "user_tag": "user",
      "assistant_tag": "assistant"
    }
  }
}
EOF

# Derive process count from visible GPUs.
NPROC_PER_NODE=$(python - <<'PY'
import os
cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
ids = [x.strip() for x in cvd.split(",") if x.strip()]
print(len(ids))
PY
)

if [[ "${NPROC_PER_NODE}" -le 0 ]]; then
  echo "ERROR: NPROC_PER_NODE is ${NPROC_PER_NODE}, check CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" >&2
  exit 1
fi

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "NPROC_PER_NODE=${NPROC_PER_NODE}"
echo "MASTER_PORT=${MASTER_PORT}"

llamafactory-cli train \
  --stage kto \
  --do_train true \
  --model_name_or_path "${MODEL_NAME_OR_PATH}" \
  --template qwen2_vl \
  --dataset_dir "${DATASET_DIR}" \
  --dataset "${DATASET_NAME}" \
  --finetuning_type lora \
  --lora_target all \
  --lora_rank 8 \
  --lora_alpha 16 \
  --lora_dropout 0.0 \
  --pref_loss "${PREF_LOSS}" \
  --kto_chosen_weight 1.0 \
  --kto_rejected_weight 1.0 \
  --cutoff_len 2048 \
  --image_max_pixels 262144 \
  --video_max_pixels 16384 \
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRAD_ACC_STEPS}" \
  --learning_rate "${LEARNING_RATE}" \
  --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.1 \
  --logging_steps "${LOGGING_STEPS}" \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit 2 \
  --plot_loss true \
  --report_to none \
  --output_dir "${OUTPUT_DIR}" \
  --overwrite_output_dir true \
  --bf16 true \
  --gradient_checkpointing true \
  --ddp_timeout 180000000 \
  --nproc_per_node "${NPROC_PER_NODE}"

