#!/bin/bash

# MODEL_NAME="Qwen/Qwen2-VL-7B-Instruct"
# MODEL_NAME="Qwen/Qwen2-VL-2B-Instruct"
MODEL_NAME="Qwen/Qwen2.5-VL-3B-Instruct"
export PYTHONPATH=src:$PYTHONPATH

python src/merge_lora_weights.py \
    --model-path output/whitelist4/checkpoint-1200 \
    --model-base $MODEL_NAME  \
    --save-model-path output/whitelist4/checkpoint-1200/merge_test \
    --safe-serialization

