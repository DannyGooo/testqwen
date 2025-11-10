#!/bin/bash

# MODEL_NAME="Qwen/Qwen2-VL-7B-Instruct"
# MODEL_NAME="Qwen/Qwen2-VL-2B-Instruct"
MODEL_NAME="Qwen/Qwen2.5-VL-3B-Instruct"
# MODEL_NAME="Qwen/Qwen2.5-VL-7B-Instruct"

# MODEL_NAME="Qwen/Qwen3-VL-4B-Instruct"

export PYTHONPATH=src:$PYTHONPATH
export TRITON_CACHE_DIR=/scratch3/len091/.triton/autotune

GLOBAL_BATCH_SIZE=128
BATCH_PER_DEVICE=2
NUM_DEVICES=2
GRAD_ACCUM_STEPS=$((GLOBAL_BATCH_SIZE / (BATCH_PER_DEVICE * NUM_DEVICES)))

# ============================================================================
# ENHANCED ANTI-REPETITION CONFIGURATION v2.0
# ============================================================================
# Comprehensive anti-repetition strategies for vision-to-code generation
#
# TRAINING-TIME LOSS TRICKS (NEW):
# - Unlikelihood training: Explicitly penalizes repeated tokens/n-grams
# - Works for all repetition types: token-level, phrase, format loops
# - Configurable via --loss_type and related parameters
#
# HYPERPARAMETER OPTIMIZATION:
# 1. Optimized LoRA rank (32 -> 24) for better generalization
# 2. Increased dropout (0.2 -> 0.3) for stronger regularization
# 3. Conservative learning rate (2e-5) maintained
# 4. Increased weight decay (0.12 -> 0.15) for L2 regularization
# 5. Extended warmup (0.03 -> 0.05) for stable training start
# 6. Label smoothing (0.15) for smoother probability targets
#
# COMPONENT FREEZING (optimized for 80k+ dataset):
# - Vision tower: UNFROZEN (allows domain adaptation)
# - LLM: FROZEN (LoRA adapters only - preserves pretrained knowledge)
# - Merger: UNFROZEN (critical for vision-text alignment)
#
# LOSS CONFIGURATION OPTIONS:
# 1. "unlikelihood" - Token + n-gram penalties (RECOMMENDED START)
#    Best for: HTML tag repetition, token loops
#    Parameters: --unlikelihood_alpha, --unlikelihood_ngram
#
# 2. "entropy_regularized" - Encourages output diversity
#    Best for: Limited vocabulary usage, similar outputs
#    Parameters: --entropy_weight
#
# 3. "hybrid_anti_repetition" - Combines all approaches
#    Best for: Severe repetition, multiple types simultaneously
#    Parameters: --hybrid_*_weight (unlikelihood/contrastive/entropy)
#
# 4. "cross_entropy" - Standard baseline (for comparison)
# ============================================================================

# If you want to tune the `embed_token` with LoRA, You need to tune `lm_head` together

# If you want to set the min pixels and max pixels for Qwen3-VL, You should set as (N * 32 * 32)

deepspeed src/train/train_sft.py \
    --use_liger True \
    --lora_enable True \
    --use_dora False \
    --lora_namespan_exclude "['lm_head', 'embed_tokens']" \
    --lora_rank 24 \
    --lora_alpha 48 \
    --lora_dropout 0.3 \
    --num_lora_modules -1 \
    --deepspeed scripts/zero2_offload.json \
    --model_id $MODEL_NAME \
    --data_path /home/len091/scratch/vision2code/dataset/qwenVersionFinueCoCo/coco_webdataset_filtered_qwen_8000_train.json \
    --image_folder /home/len091/scratch/vision2code/dataset/qwenVersionFinueCoCo \
    --eval_path /home/len091/scratch/vision2code/dataset/qwenVersionFinueCoCo/coco_webdataset_filtered_qwen_8000_val.json \
    --eval_image_folder /home/len091/scratch/vision2code/dataset/qwenVersionFinueCoCo \
    --remove_unused_columns False \
    --freeze_vision_tower False \
    --freeze_llm True \
    --freeze_merger False \
    --bf16 True \
    --fp16 False \
    --disable_flash_attn2 False \
    --output_dir output/anti_repetition_v2_unlikelihood \
    --num_train_epochs 1 \
    --per_device_train_batch_size $BATCH_PER_DEVICE \
    --gradient_accumulation_steps $GRAD_ACCUM_STEPS \
    --image_min_pixels $((256 * 28 * 28)) \
    --image_max_pixels $((1280 * 28 * 28)) \
    --learning_rate 2e-5 \
    --merger_lr 8e-6 \
    --vision_lr 2e-6 \
    --weight_decay 0.15 \
    --warmup_ratio 0.05 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --gradient_checkpointing True \
    --label_smoothing_factor 0.15 \
    --max_grad_norm 0.75 \
    --report_to tensorboard \
    --lazy_preprocess True \
    --eval_strategy "steps" \
    --eval_steps 200 \
    --per_device_eval_batch_size 8 \
    --save_strategy "steps" \
    --save_steps 200 \
    --save_total_limit 5 \
    --load_best_model_at_end True \
    --metric_for_best_model "loss" \
    --greater_is_better False \
    --dataloader_num_workers 4 \
    --loss_type "hybrid_anti_repetition" \
    --hybrid_unlikelihood_weight 1.5 \
    --hybrid_contrastive_weight 0.5 \
    --hybrid_entropy_weight 0.03 \
    --unlikelihood_ngram 6 \
    --unlikelihood_history_window 30 \
    --use_sequence_unlikelihood True

# ============================================================================
# ALTERNATIVE LOSS CONFIGURATIONS (comment/uncomment as needed)
# ============================================================================

# OPTION 1: Unlikelihood (Current - RECOMMENDED for code/HTML repetition)
# Already enabled above with:
#   --loss_type "unlikelihood"
#   --unlikelihood_alpha 1.5          # Higher weight for code (vs 1.0 for text)
#   --unlikelihood_ngram 6            # Longer patterns for code (vs 4 for text)
#   --unlikelihood_history_window 30  # Look further back (vs 20 default)

# OPTION 2: Entropy Regularized (for vocabulary diversity)
# Uncomment to use:
#   --loss_type "entropy_regularized" \
#   --entropy_weight 0.03 \

# OPTION 3: Hybrid (combines unlikelihood + contrastive + entropy)
# Use for severe/multiple repetition types. Uncomment to use:
#   --loss_type "hybrid_anti_repetition" \
#   --hybrid_unlikelihood_weight 1.5 \
#   --hybrid_contrastive_weight 0.5 \
#   --hybrid_entropy_weight 0.03 \
#   --unlikelihood_ngram 6 \
#   --unlikelihood_history_window 30 \

# OPTION 4: Baseline (standard cross-entropy for comparison)
# Uncomment to use:
#   --loss_type "cross_entropy" \

# ============================================================================
# TUNING GUIDE FOR YOUR SPECIFIC REPETITION PATTERN
# ============================================================================
#
# For <div class="clear"></div> repetition:
#   ✓ Current config is optimized (ngram=6 catches full tag pattern)
#   ✓ Alpha=1.5 provides strong penalty
#   ✓ History_window=30 prevents distant repetitions
#
# For shorter repetitions (word/token level):
#   - Reduce unlikelihood_ngram to 3-4
#   - Reduce history_window to 15-20
#   - Keep alpha at 1.0-1.5
#
# For format loops (Step 1, Step 2, Step 1...):
#   - Use hybrid_anti_repetition mode
#   - Enable contrastive component (catches structural similarity)
#   - Set hybrid_contrastive_weight to 0.5
#
# If repetition persists after training:
#   - Increase unlikelihood_alpha to 2.0
#   - Switch to hybrid mode
#   - Consider freezing vision tower (add --freeze_vision_tower True)
#
# Monitor training with:
#   tensorboard --logdir output/anti_repetition_v2_unlikelihood
# ============================================================================