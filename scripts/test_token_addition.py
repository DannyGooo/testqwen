#!/usr/bin/env python
"""
Test script to verify the token addition and LoRA merging pipeline.
This script checks that HTML tokens are properly added, saved, and preserved
through the training and merging process.
"""

import os
import sys
import json
from transformers import AutoProcessor, AutoTokenizer
from pathlib import Path

def test_checkpoint_tokenizer(checkpoint_path, expected_tokens=None):
    """Test if a checkpoint has the correct tokenizer with extended vocabulary."""
    print(f"\nTesting checkpoint: {checkpoint_path}")
    print("-" * 60)

    # Check if tokenizer files exist
    tokenizer_files = [
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json"
    ]

    missing_files = []
    for file in tokenizer_files:
        file_path = os.path.join(checkpoint_path, file)
        if os.path.exists(file_path):
            print(f"  ✓ Found: {file}")
        else:
            print(f"  ✗ Missing: {file}")
            missing_files.append(file)

    if missing_files:
        print(f"\n⚠️  WARNING: Missing tokenizer files may cause issues during merging!")
        return False

    # Try to load the tokenizer
    try:
        processor = AutoProcessor.from_pretrained(checkpoint_path)
        tokenizer = processor.tokenizer
        vocab_size = len(tokenizer)
        print(f"\n  Tokenizer loaded successfully")
        print(f"  Vocabulary size: {vocab_size}")

        # Check for specific HTML tokens if provided
        if expected_tokens:
            print(f"\n  Checking for HTML structural tokens:")
            found_count = 0
            missing_tokens = []

            for token in expected_tokens[:10]:  # Check first 10 tokens
                if token in tokenizer.get_vocab():
                    found_count += 1
                    print(f"    ✓ '{token}' found")
                else:
                    missing_tokens.append(token)
                    print(f"    ✗ '{token}' missing")

            if missing_tokens:
                print(f"\n  ⚠️  {len(missing_tokens)} expected tokens are missing!")
                return False
            else:
                print(f"\n  ✓ All checked tokens are present in vocabulary")
                return True

    except Exception as e:
        print(f"\n  ✗ Error loading tokenizer: {e}")
        return False

    return True

def check_config_vocab_size(checkpoint_path):
    """Check the vocab_size in the config.json file."""
    config_path = os.path.join(checkpoint_path, "config.json")

    if not os.path.exists(config_path):
        print(f"  ✗ config.json not found")
        return None

    try:
        with open(config_path, 'r') as f:
            config = json.load(f)

        vocab_size = config.get('vocab_size', None)
        text_config_vocab = None

        if 'text_config' in config and 'vocab_size' in config['text_config']:
            text_config_vocab = config['text_config']['vocab_size']

        print(f"\n  Config vocabulary sizes:")
        print(f"    config.vocab_size: {vocab_size}")
        if text_config_vocab:
            print(f"    config.text_config.vocab_size: {text_config_vocab}")

        return vocab_size

    except Exception as e:
        print(f"  ✗ Error reading config: {e}")
        return None

def compare_checkpoints(base_model, lora_checkpoint, merged_model=None):
    """Compare vocabulary sizes across base model, LoRA checkpoint, and merged model."""
    print("\n" + "="*60)
    print("VOCABULARY SIZE COMPARISON")
    print("="*60)

    results = {}

    # Check base model
    if base_model:
        print(f"\n1. Base Model: {base_model}")
        try:
            proc = AutoProcessor.from_pretrained(base_model)
            base_vocab_size = len(proc.tokenizer)
            print(f"   Vocabulary size: {base_vocab_size}")
            results['base'] = base_vocab_size
        except Exception as e:
            print(f"   ✗ Error: {e}")
            results['base'] = None

    # Check LoRA checkpoint
    if lora_checkpoint and os.path.exists(lora_checkpoint):
        print(f"\n2. LoRA Checkpoint: {lora_checkpoint}")
        config_vocab = check_config_vocab_size(lora_checkpoint)

        # Try to load tokenizer
        try:
            proc = AutoProcessor.from_pretrained(lora_checkpoint)
            lora_vocab_size = len(proc.tokenizer)
            print(f"   Tokenizer vocabulary size: {lora_vocab_size}")
            results['lora_tokenizer'] = lora_vocab_size
        except:
            print(f"   ✗ No tokenizer found in checkpoint")
            results['lora_tokenizer'] = None

        results['lora_config'] = config_vocab

    # Check merged model
    if merged_model and os.path.exists(merged_model):
        print(f"\n3. Merged Model: {merged_model}")
        config_vocab = check_config_vocab_size(merged_model)

        try:
            proc = AutoProcessor.from_pretrained(merged_model)
            merged_vocab_size = len(proc.tokenizer)
            print(f"   Tokenizer vocabulary size: {merged_vocab_size}")
            results['merged_tokenizer'] = merged_vocab_size
        except Exception as e:
            print(f"   ✗ Error: {e}")
            results['merged_tokenizer'] = None

        results['merged_config'] = config_vocab

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    if 'base' in results and 'lora_config' in results:
        if results['lora_config'] and results['base']:
            diff = results['lora_config'] - results['base']
            if diff > 0:
                print(f"✓ LoRA config shows {diff} additional tokens added (from {results['base']} to {results['lora_config']})")
            else:
                print(f"⚠️  No additional tokens detected in LoRA config")

    if 'lora_tokenizer' in results and results['lora_tokenizer']:
        if 'lora_config' in results and results['lora_config']:
            if results['lora_tokenizer'] == results['lora_config']:
                print(f"✓ LoRA tokenizer matches config vocab size: {results['lora_tokenizer']}")
            else:
                print(f"✗ MISMATCH: LoRA tokenizer ({results['lora_tokenizer']}) != config ({results['lora_config']})")
    else:
        print(f"⚠️  WARNING: No tokenizer found in LoRA checkpoint - this will cause merging issues!")

    if 'merged_tokenizer' in results and 'merged_config' in results:
        if results['merged_tokenizer'] and results['merged_config']:
            if results['merged_tokenizer'] == results['merged_config']:
                print(f"✓ Merged model tokenizer matches config: {results['merged_tokenizer']}")
            else:
                print(f"✗ MISMATCH: Merged tokenizer ({results['merged_tokenizer']}) != config ({results['merged_config']})")

    return results

def main():
    # Define expected HTML structural tokens
    structural_tags = [
        "html", "body", "head", "div", "span", "ul", "ol", "li",
        "section", "header", "footer", "main", "nav",
    ]
    expected_tokens = [tok for tag in structural_tags for tok in (f"<{tag}>", f"</{tag}>")]

    print("Token Addition Pipeline Test")
    print("="*60)

    # You can modify these paths based on your setup
    base_model = "Qwen/Qwen2.5-VL-3B-Instruct"
    lora_checkpoint = "output/whitelist_bothHeader-embed/checkpoint-1400"
    merged_model = "output/whitelist_bothHeader-embed/checkpoint-1400/merge_test"

    # Test LoRA checkpoint
    if os.path.exists(lora_checkpoint):
        test_checkpoint_tokenizer(lora_checkpoint, expected_tokens)
    else:
        print(f"LoRA checkpoint not found: {lora_checkpoint}")

    # Compare all checkpoints
    compare_checkpoints(base_model, lora_checkpoint, merged_model)

    print("\n" + "="*60)
    print("Test completed!")
    print("="*60)

if __name__ == "__main__":
    main()