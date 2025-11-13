#!/usr/bin/env python
"""
Test if HTML tokens are already in the base tokenizer.
"""

import json
import os

def check_base_vocab():
    """Check if a saved base tokenizer has HTML tokens."""

    # First, check if we have a local base tokenizer saved anywhere
    base_paths = [
        "/home/len091/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots",
        "/scratch3/len091/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct",
    ]

    print("Looking for base model tokenizer...")
    print("-" * 60)

    found_base = False
    for base_path in base_paths:
        if os.path.exists(base_path):
            print(f"Checking: {base_path}")
            # Find vocab.json in subdirectories
            for root, dirs, files in os.walk(base_path):
                if "vocab.json" in files:
                    vocab_path = os.path.join(root, "vocab.json")
                    print(f"Found vocab.json at: {vocab_path}")

                    try:
                        with open(vocab_path, 'r') as f:
                            vocab = json.load(f)
                        print(f"  Base vocabulary size: {len(vocab)}")

                        # Check for HTML tokens
                        html_tokens = ["<html>", "</html>", "<body>", "</body>", "<div>", "</div>"]
                        found_html = []
                        missing_html = []

                        for token in html_tokens:
                            if token in vocab:
                                found_html.append(token)
                            else:
                                missing_html.append(token)

                        if found_html:
                            print(f"  HTML tokens ALREADY in base: {found_html}")
                        if missing_html:
                            print(f"  HTML tokens MISSING in base: {missing_html}")

                        found_base = True
                        break

                    except Exception as e:
                        print(f"  Error reading vocab: {e}")

            if found_base:
                break

    if not found_base:
        print("Could not find base model tokenizer locally.")
        print("\nExpected behavior:")
        print("- Qwen2.5-VL base models typically have ~151,643-151,665 tokens")
        print("- HTML structural tokens are usually NOT in the base vocabulary")
        print("- The training script should add these tokens, increasing vocab size")

    # Now check our checkpoint
    print("\n" + "="*60)
    print("Checking our checkpoint tokenizer")
    print("="*60)

    checkpoint_vocab = "output/whitelist_bothHeader-embed/checkpoint-1400/vocab.json"
    if os.path.exists(checkpoint_vocab):
        with open(checkpoint_vocab, 'r') as f:
            vocab = json.load(f)

        print(f"Checkpoint vocabulary size: {len(vocab)}")

        # Look for any HTML-like tokens
        html_like = []
        for token in vocab.keys():
            if token.startswith("<") and token.endswith(">"):
                html_like.append(token)

        if html_like:
            print(f"\nFound {len(html_like)} HTML-like tokens:")
            for i, token in enumerate(html_like[:20]):  # Show first 20
                print(f"  {token}")
            if len(html_like) > 20:
                print(f"  ... and {len(html_like) - 20} more")
        else:
            print("\nNo HTML-like tokens found in checkpoint vocabulary!")

    # Check config vs tokenizer mismatch
    print("\n" + "="*60)
    print("Vocabulary Size Mismatch Analysis")
    print("="*60)

    config_path = "output/whitelist_bothHeader-embed/checkpoint-1400/config.json"
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)

        config_vocab = config.get('vocab_size', 0)
        tokenizer_vocab = len(vocab) if 'vocab' in locals() else 0

        print(f"Config vocab_size: {config_vocab}")
        print(f"Tokenizer vocab size: {tokenizer_vocab}")
        print(f"Difference: {config_vocab - tokenizer_vocab}")

        if config_vocab > tokenizer_vocab:
            print("\n⚠️  CRITICAL ISSUE DETECTED:")
            print("The model expects MORE tokens than the tokenizer provides!")
            print("This means:")
            print("1. The model was trained with additional tokens")
            print("2. But the tokenizer wasn't saved with those tokens")
            print("3. This will cause errors during inference")
            print("\nThe fixes we implemented should prevent this in future training runs.")

if __name__ == "__main__":
    check_base_vocab()