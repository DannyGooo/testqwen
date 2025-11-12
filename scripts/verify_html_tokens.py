#!/usr/bin/env python3
"""
Verification script to diagnose HTML token issues in merged Qwen2.5-VL model.
This script checks if the tokenizer and model embeddings are properly configured.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

def main():
    # Model path
    model_path = "/scratch3/len091/vision2code/trainingScript/qwen3vl-flash-attn/output/whitelist/checkpoint-300/merge_test"

    print("="*80)
    print("HTML TOKEN VERIFICATION SCRIPT")
    print("="*80)
    print(f"\nModel path: {model_path}\n")

    # Step 1: Load processor
    print("[1/5] Loading processor...")
    processor = AutoProcessor.from_pretrained(model_path)
    tokenizer = processor.tokenizer
    print(f"✓ Processor loaded")

    # Step 2: Check vocabulary size
    print("\n[2/5] Checking vocabulary sizes...")
    vocab_size = len(tokenizer)
    print(f"  Tokenizer vocabulary size: {vocab_size}")

    # Count HTML tokens in added_tokens
    html_tokens = [token for token in tokenizer.added_tokens_encoder.keys()
                   if token.startswith('<') and token.endswith('>')
                   and not token.startswith('<|')]
    num_html_tokens = len(html_tokens)
    print(f"  HTML tokens found: {num_html_tokens}")
    print(f"  Expected: 210-214 HTML tokens (105 tags × 2 tokens each)")

    # Allow range of 210-214 tokens (accounts for minor variations)
    if num_html_tokens < 210 or num_html_tokens > 214:
        print(f"  ⚠️  WARNING: Expected 210-214 HTML tokens but found {num_html_tokens}")
    else:
        print(f"  ✓ Correct number of HTML tokens")

    # Step 3: Test HTML tokenization
    print("\n[3/5] Testing HTML tokenization...")
    test_html_tags = ['<div>', '</div>', '<p>', '</p>', '<html>', '</html>']

    all_single_tokens = True
    for tag in test_html_tags:
        token_ids = tokenizer.encode(tag, add_special_tokens=False)
        is_single = len(token_ids) == 1
        status = "✓" if is_single else "✗"
        print(f"  {status} '{tag}' -> {token_ids} ({len(token_ids)} token{'s' if len(token_ids) != 1 else ''})")
        if not is_single:
            all_single_tokens = False
            decoded = [tokenizer.decode([tid]) for tid in token_ids]
            print(f"      Decoded as: {decoded}")

    if all_single_tokens:
        print("  ✓ All HTML tags tokenize as single tokens")
    else:
        print("  ✗ ERROR: Some HTML tags are being split into multiple tokens!")
        print("      This means the tokenizer doesn't recognize HTML as special tokens.")

    # Step 4: Test decoding
    print("\n[4/5] Testing HTML token decoding...")
    test_ids = [151709, 151710, 151711, 151712]  # <div>, </div>, <p>, </p>

    all_decode_correctly = True
    for token_id in test_ids:
        try:
            decoded = tokenizer.decode([token_id])
            print(f"  Token ID {token_id} -> '{decoded}'")
            if not decoded.startswith('<'):
                print(f"      ⚠️  WARNING: Doesn't look like HTML tag")
                all_decode_correctly = False
        except Exception as e:
            print(f"  ✗ Error decoding token ID {token_id}: {e}")
            all_decode_correctly = False

    if all_decode_correctly:
        print("  ✓ HTML token IDs decode correctly")

    # Step 5: Load model and check embeddings
    print("\n[5/5] Loading model and checking embeddings...")
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="cpu",  # Load on CPU for verification
            low_cpu_mem_usage=True
        )
        print(f"✓ Model loaded")

        # Check embedding sizes
        input_embeddings = model.get_input_embeddings()
        output_embeddings = model.get_output_embeddings()

        input_emb_size = input_embeddings.weight.shape[0]
        output_emb_size = output_embeddings.weight.shape[0]
        config_vocab_size = model.config.vocab_size
        text_vocab_size = model.config.text_config.vocab_size

        print(f"\n  Embedding matrix sizes:")
        print(f"    Input embeddings:  {input_emb_size}")
        print(f"    Output embeddings: {output_emb_size}")
        print(f"    Config vocab_size: {config_vocab_size}")
        print(f"    Text vocab_size:   {text_vocab_size}")
        print(f"    Tokenizer size:    {vocab_size}")

        # Check for mismatches
        issues = []
        if input_emb_size != vocab_size:
            issues.append(f"Input embeddings ({input_emb_size}) != tokenizer ({vocab_size})")
        if output_emb_size != vocab_size:
            issues.append(f"Output embeddings ({output_emb_size}) != tokenizer ({vocab_size})")

        if issues:
            print(f"\n  ✗ CRITICAL ISSUES FOUND:")
            for issue in issues:
                print(f"    - {issue}")
            print(f"  This will cause errors during generation!")
        else:
            print(f"  ✓ All sizes match correctly")

        # Check if HTML token embeddings are trained (not zero)
        print(f"\n  Checking HTML token embeddings...")
        html_token_id = 151709  # <div>
        if html_token_id < input_emb_size:
            emb_vector = input_embeddings.weight[html_token_id]
            is_zero = torch.all(emb_vector == 0).item()
            norm = emb_vector.norm().item()
            print(f"    Token {html_token_id} ('<div>'):")
            print(f"      Embedding norm: {norm:.4f}")
            if is_zero:
                print(f"      ✗ WARNING: Embedding is all zeros (not trained)")
            else:
                print(f"      ✓ Embedding is non-zero (trained)")
        else:
            print(f"    ✗ Token ID {html_token_id} exceeds embedding matrix size!")

    except Exception as e:
        print(f"✗ Error loading model: {e}")
        import traceback
        traceback.print_exc()

    # Final summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)

    if (210 <= num_html_tokens <= 214) and all_single_tokens and all_decode_correctly:
        print("✓ PASSED: Tokenizer has HTML tokens and they work correctly")
        print("\nIf inference still doesn't produce HTML, check:")
        print("  1. Are you using the correct model path?")
        print("  2. Are generation parameters filtering HTML tokens?")
        print("  3. Was the model trained on HTML generation tasks?")
        print("  4. Try running the inference test script to debug further")
    else:
        print("✗ FAILED: Issues detected with HTML token configuration")
        print("\nProblems found:")
        if num_html_tokens < 210 or num_html_tokens > 214:
            print(f"  - Wrong number of HTML tokens ({num_html_tokens} instead of 210-214)")
        if not all_single_tokens:
            print(f"  - HTML tags are being split into multiple tokens")
        if not all_decode_correctly:
            print(f"  - HTML token IDs don't decode correctly")
        print("\nRecommended fix:")
        print("  1. Fix src/utils.py line 56 to load processor from checkpoint")
        print("  2. Re-merge the LoRA checkpoint")
        print("  3. Run this verification script again")

    print("="*80)

if __name__ == "__main__":
    main()
