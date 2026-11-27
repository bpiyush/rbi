#!/usr/bin/env bash
# Portable extraction of JohanssonBench's Qwen3-VL SFT recipe (MIT).
# Run in a separate ms-swift environment; see docs/recognition.md.
set -euo pipefail
if [[ $# -ne 4 ]]; then
  echo "Usage: $0 MODEL TRAIN_JSONL VALIDATION_JSONL OUTPUT_DIR" >&2
  exit 2
fi
export FORCE_QWENVL_VIDEO_READER=torchvision
export IMAGE_MAX_TOKEN_NUM=1024
export VIDEO_MAX_TOKEN_NUM=128
export FPS_MAX_FRAMES=16
export NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
swift sft \
  --model "$1" --dataset "$2" --val_dataset "$3" --output_dir "$4" \
  --tuner_type lora --torch_dtype bfloat16 --num_train_epochs 3 \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
  --attn_impl sdpa --padding_free false --learning_rate 1e-4 \
  --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
  --freeze_vit true --freeze_aligner true --packing false \
  --gradient_checkpointing true --vit_gradient_checkpointing false \
  --gradient_accumulation_steps 4 --eval_steps 200 --save_steps 200 \
  --save_total_limit 3 --logging_steps 10 --max_length 4096 \
  --warmup_ratio 0.05 --deepspeed zero2 \
  --dataset_num_proc 4 --dataloader_num_workers 4 --report_to none
