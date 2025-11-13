#!/bin/bash

echo "=========================================="
echo "Checking Current Checkpoint State"
echo "=========================================="

CHECKPOINT_DIR="output/whitelist_bothHeader-embed/checkpoint-1400/global_step1400"

echo ""
echo "Checkpoint directory: $CHECKPOINT_DIR"
echo ""

if [ -d "$CHECKPOINT_DIR" ]; then
    echo "Files in checkpoint directory:"
    ls -la "$CHECKPOINT_DIR" | head -20
    echo ""

    # Check for tokenizer files
    echo "Checking for tokenizer files:"
    for file in tokenizer_config.json tokenizer.json special_tokens_map.json vocab.json merges.txt; do
        if [ -f "$CHECKPOINT_DIR/$file" ]; then
            echo "  ✓ Found: $file"
        else
            echo "  ✗ Missing: $file"
        fi
    done
    echo ""

    # Check config.json for vocab_size
    if [ -f "$CHECKPOINT_DIR/config.json" ]; then
        echo "Vocabulary size in config.json:"
        grep -o '"vocab_size":[^,}]*' "$CHECKPOINT_DIR/config.json" | head -5
    fi
    echo ""

    # Check for LoRA adapter files
    echo "Checking for LoRA adapter files:"
    for file in adapter_config.json adapter_model.bin adapter_model.safetensors; do
        if [ -f "$CHECKPOINT_DIR/$file" ]; then
            echo "  ✓ Found: $file"
            if [ "$file" = "adapter_config.json" ]; then
                echo "    Content preview:"
                head -20 "$CHECKPOINT_DIR/$file"
            fi
        else
            echo "  ✗ Missing: $file"
        fi
    done
    echo ""

    # Check for non-LoRA state dict
    if [ -f "$CHECKPOINT_DIR/non_lora_state_dict.bin" ]; then
        echo "✓ Found: non_lora_state_dict.bin"
        echo "  Size: $(du -h "$CHECKPOINT_DIR/non_lora_state_dict.bin" | cut -f1)"
    else
        echo "✗ Missing: non_lora_state_dict.bin"
    fi
else
    echo "ERROR: Checkpoint directory does not exist!"
    echo "Available checkpoints in output/whitelist_bothHeader-embed/:"
    ls -la output/whitelist_bothHeader-embed/ 2>/dev/null | grep checkpoint || echo "No checkpoints found"
fi

echo ""
echo "=========================================="
echo "Running Python test script..."
echo "=========================================="

export PYTHONPATH=src:$PYTHONPATH
python scripts/test_token_addition.py