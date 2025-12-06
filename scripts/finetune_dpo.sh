#!/bin/bash


MODEL_NAME="Qwen/Qwen2.5-VL-3B-Instruct"

GLOBAL_BATCH_SIZE=128
BATCH_PER_DEVICE=2
NUM_DEVICES=4
GRAD_ACCUM_STEPS=$((GLOBAL_BATCH_SIZE / (BATCH_PER_DEVICE * NUM_DEVICES)))

export PYTHONPATH=src:$PYTHONPATH

deepspeed src/train/train_dpo.py \
    --dpo_loss "ipo_divergence" \
    --divergence_weight_before 0.1 \
    --precompute_ref_log_probs False \
    --beta 0.5 \
    --label_smoothing 0.1 \
    --use_weighting True \
    --rpo_alpha 0.5 \
    --max_completion_length 8192 \
    --use_liger True \
    --lora_enable True \
    --lora_rank 64 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --num_lora_modules -1 \
    --lora_namespan_exclude "['lm_head', 'embed_tokens']" \
    --deepspeed scripts/zero3_offload.json \
    --model_id $MODEL_NAME \
    --data_path /home/len091/scratch/vision2code/dataset/qwenVersionFinueCoCo/coco_webdataset_8000_dpo.json \
    --image_folder /home/len091/scratch/vision2code/dataset/qwenVersionFinueCoCo \
    --remove_unused_columns False \
    --freeze_vision_tower False \
    --freeze_llm True \
    --freeze_merger False \
    --bf16 True \
    --fp16 False \
    --disable_flash_attn2 False \
    --output_dir output/dpo_lora \
    --num_train_epochs 1 \
    --per_device_train_batch_size $BATCH_PER_DEVICE \
    --gradient_accumulation_steps $GRAD_ACCUM_STEPS \
    --image_min_pixels $((512 * 28 * 28)) \
    --image_max_pixels $((1280 * 28 * 28)) \
    --learning_rate 2e-5 \
    --merger_lr 5e-6 \
    --vision_lr 1e-6 \
    --weight_decay 0.1 \
    --warmup_ratio 0.1 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --gradient_checkpointing True \
    --report_to tensorboard \
    --lazy_preprocess True \
    --save_strategy "steps" \
    --save_steps 200 \
    --save_total_limit 10 \
    --dataloader_num_workers 4