#!/bin/bash

# MODEL_NAME="Qwen/Qwen2-VL-7B-Instruct"
# MODEL_NAME="Qwen/Qwen2-VL-2B-Instruct"
MODEL_NAME="Qwen/Qwen2.5-VL-3B-Instruct"

export PYTHONPATH=src:$PYTHONPATH

python src/merge_lora_weights.py \
    --model-path /home/len091/scratch/vision2code/trainingScript/qwen3vl-flash-attn/output/dpo_lora_2/checkpoint-300 \
    --model-base $MODEL_NAME  \
    --save-model-path /home/len091/scratch/vision2code/trainingScript/qwen3vl-flash-attn/output/dpo_lora_2/checkpoint-300/Qwen2.5-VL-merged-bf16 \
    --safe-serialization