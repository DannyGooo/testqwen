#!/usr/bin/env python
"""
Simple script to check vocabulary sizes in config files.
"""

import json
import os
import sys

def check_config(path, label):
    """Check config.json for vocabulary size."""
    config_path = os.path.join(path, "config.json")

    print(f"\n{label}: {path}")
    print("-" * 60)

    if not os.path.exists(config_path):
        print(f"  ✗ config.json not found")
        return None

    try:
        with open(config_path, 'r') as f:
            config = json.load(f)

        vocab_size = config.get('vocab_size', None)
        text_vocab_size = None

        if 'text_config' in config and 'vocab_size' in config['text_config']:
            text_vocab_size = config['text_config']['vocab_size']

        print(f"  config.vocab_size: {vocab_size}")
        if text_vocab_size:
            print(f"  text_config.vocab_size: {text_vocab_size}")

        return vocab_size

    except Exception as e:
        print(f"  ✗ Error reading config: {e}")
        return None

def check_tokenizer_config(path, label):
    """Check tokenizer_config.json."""
    tokenizer_path = os.path.join(path, "tokenizer_config.json")
    vocab_path = os.path.join(path, "vocab.json")

    if os.path.exists(tokenizer_path):
        print(f"  ✓ tokenizer_config.json found")

        # Check vocab.json size
        if os.path.exists(vocab_path):
            try:
                with open(vocab_path, 'r') as f:
                    vocab = json.load(f)
                print(f"  Vocabulary entries in vocab.json: {len(vocab)}")
            except:
                print(f"  ✗ Could not read vocab.json")
    else:
        print(f"  ✗ tokenizer_config.json not found")

def check_adapter_config(path):
    """Check adapter_config.json for LoRA info."""
    adapter_path = os.path.join(path, "adapter_config.json")

    if os.path.exists(adapter_path):
        print(f"\n  LoRA Adapter Configuration:")
        try:
            with open(adapter_path, 'r') as f:
                adapter = json.load(f)

            print(f"    base_model_name_or_path: {adapter.get('base_model_name_or_path', 'N/A')}")
            print(f"    rank (r): {adapter.get('r', 'N/A')}")
            print(f"    alpha: {adapter.get('alpha', 'N/A')}")
            print(f"    target_modules: {adapter.get('target_modules', 'N/A')[:100]}...")

        except Exception as e:
            print(f"    ✗ Could not read adapter_config.json: {e}")

def main():
    print("="*60)
    print("Vocabulary Size Check")
    print("="*60)

    checkpoint_path = "output/whitelist_bothHeader-embed/checkpoint-1400"

    # Check checkpoint
    if os.path.exists(checkpoint_path):
        vocab_size = check_config(checkpoint_path, "LoRA Checkpoint")
        check_tokenizer_config(checkpoint_path, "LoRA Checkpoint")
        check_adapter_config(checkpoint_path)

        # Check for HTML tokens in vocab.json
        vocab_path = os.path.join(checkpoint_path, "vocab.json")
        if os.path.exists(vocab_path):
            print(f"\n  Checking for HTML tokens in vocabulary:")
            try:
                with open(vocab_path, 'r') as f:
                    vocab = json.load(f)

                html_tokens = ["<html>", "</html>", "<body>", "</body>", "<div>", "</div>"]
                found_count = 0

                for token in html_tokens:
                    if token in vocab:
                        print(f"    ✓ Found '{token}'")
                        found_count += 1
                    else:
                        print(f"    ✗ Missing '{token}'")

                print(f"\n  Summary: {found_count}/{len(html_tokens)} HTML tokens found")

            except Exception as e:
                print(f"    ✗ Could not check vocab.json: {e}")
    else:
        print(f"✗ Checkpoint not found: {checkpoint_path}")

    # Check if merged model exists
    merged_path = os.path.join(checkpoint_path, "merge_test")
    if os.path.exists(merged_path):
        check_config(merged_path, "Merged Model")
        check_tokenizer_config(merged_path, "Merged Model")
    else:
        print(f"\n✗ Merged model not found: {merged_path}")
        print("  (Run scripts/merge_lora.sh to create it)")

    print("\n" + "="*60)
    print("Summary")
    print("="*60)

    # Calculate expected sizes
    base_vocab = 151665  # Qwen2.5-VL-3B base vocabulary size
    html_tags = ["html", "body", "head", "div", "span", "ul", "ol", "li",
                 "section", "header", "footer", "main", "nav"]
    expected_tokens = len([tok for tag in html_tags for tok in (f"<{tag}>", f"</{tag}>")])

    print(f"Base model vocab size: {base_vocab}")
    print(f"Expected HTML tokens: {expected_tokens} ({len(html_tags)} tags × 2)")
    print(f"Expected total vocab: {base_vocab + expected_tokens}")

    if os.path.exists(checkpoint_path):
        config_path = os.path.join(checkpoint_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            actual_vocab = config.get('vocab_size', 0)
            diff = actual_vocab - base_vocab

            print(f"\nActual checkpoint vocab: {actual_vocab}")
            print(f"Tokens added: {diff}")

            if diff == expected_tokens:
                print(f"✓ Correct number of tokens added!")
            elif diff > 0:
                print(f"⚠️  Added {diff} tokens, expected {expected_tokens}")
            else:
                print(f"✗ No tokens were added!")

if __name__ == "__main__":
    main()