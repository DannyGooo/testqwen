#!/bin/bash
#SBATCH --job-name=anti_repetition_training
#SBATCH --account=OD-226476
#SBATCH --time=24:00:00
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=2
#SBATCH --mem=200GB
#SBATCH --partition=gpu
#SBATCH --output=virga/logs/anti_repetition_training.out
#SBATCH --error=virga/logs/anti_repetition_training.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --export=ALL

# ================================================
# Virga HPC Cluster SLURM Batch Script
# Qwen2-VL Fine-tuning with LoRA
# ================================================
#
# This batch script delegates to the interactive training script,
# which contains all the training logic. This ensures consistency
# between batch and interactive modes.
#
# ================================================

set -euo pipefail

echo "========================================="
echo "SLURM Batch Job Information"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Partition: $SLURM_JOB_PARTITION"
echo "Node: $SLURM_JOB_NODELIST"
echo "CPUs per task: $SLURM_CPUS_PER_TASK"
echo "GPUs per node: $SLURM_GPUS_PER_NODE"
echo "Memory: 120GB"
echo "Account: $SLURM_JOB_ACCOUNT"
echo "Submit directory: $SLURM_SUBMIT_DIR"
echo "Start time: $(date)"
echo "========================================="
echo ""

# Ensure logs directory exists
mkdir -p "${SLURM_SUBMIT_DIR}/virga/logs"

# Activate conda environment
echo "Activating conda environment: qwen3vl-flash-attn"
eval "$(/apps/miniforge3/24.9.0/bin/conda shell.bash hook)"
conda activate qwen3vl-flash-attn

# Verify environment activation
echo "Python: $(which python)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo ""

# Path to the interactive training script
TRAINING_SCRIPT="${SLURM_SUBMIT_DIR}/output/anti_repetition_training/finetune_lora.sh"
# TRAINING_SCRIPT="${SLURM_SUBMIT_DIR}/scripts/finetune.sh"

# Verify the training script exists
if [ ! -f "$TRAINING_SCRIPT" ]; then
    echo "ERROR: Training script not found at: $TRAINING_SCRIPT"
    echo "Please ensure the interactive script exists"
    exit 1
fi

# Make sure it's executable
chmod +x "$TRAINING_SCRIPT"

echo "Delegating to interactive training script..."
echo "Script: $TRAINING_SCRIPT"
echo ""
echo "========================================="
echo ""

# Execute the training script
# The script will handle all environment setup, dataset preparation,
# training execution, and cleanup
bash "$TRAINING_SCRIPT"

# Capture and pass through the exit status
EXIT_STATUS=$?

echo ""
echo "========================================="
echo "SLURM Batch Job Completed"
echo "========================================="
echo "End time: $(date)"
echo "Exit status: $EXIT_STATUS"
echo "========================================="

exit $EXIT_STATUS
