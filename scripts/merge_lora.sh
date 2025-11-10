#!/bin/bash

# MODEL_NAME="Qwen/Qwen2-VL-7B-Instruct"
# MODEL_NAME="Qwen/Qwen2-VL-2B-Instruct"
MODEL_NAME="Qwen/Qwen2.5-VL-3B-Instruct"

export PYTHONPATH=src:$PYTHONPATH
export TRITON_CACHE_DIR=/scratch3/len091/.triton/autotune

python src/merge_lora_weights.py \
    --model-path output/anti_repetition_training/checkpoint-693\
    --model-base $MODEL_NAME  \
    --save-model-path output/anti_repetition_training/checkpoint-693/merge_test \
    --safe-serialization