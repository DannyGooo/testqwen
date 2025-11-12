#!/usr/bin/env python3
"""
Simple inference test for HTML generation with Qwen2.5-VL.
This script tests if the model can generate HTML tags properly.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from PIL import Image
import requests
from io import BytesIO

def load_model(model_path, device="cuda"):
    """Load the merged model and processor."""
    print(f"Loading model from: {model_path}")

    processor = AutoProcessor.from_pretrained(model_path)
    print(f"✓ Processor loaded (vocab size: {len(processor.tokenizer)})")

    # Verify HTML tokens are present in the vocabulary
    print("\n=== HTML Token Verification ===")
    html_test_tokens = ['<html>', '</html>', '<div>', '</div>', '<p>', '</p>',
                        '<body>', '</body>', '<head>', '</head>', '<span>', '</span>']
    html_tokens_found = 0
    for token in html_test_tokens:
        token_id = processor.tokenizer.convert_tokens_to_ids(token)
        is_special = token_id in processor.tokenizer.all_special_ids
        # Token is in vocab if it's not the unknown token ID
        in_vocab = token_id != processor.tokenizer.unk_token_id
        if in_vocab:
            html_tokens_found += 1
        status = "✓" if in_vocab else "✗"
        print(f"  {status} '{token}': ID={token_id}, In Vocab={in_vocab}, Is Special={is_special}")

    print(f"\nHTML tokens found: {html_tokens_found}/{len(html_test_tokens)}")
    print(f"Total vocab size: {len(processor.tokenizer)}")
    print(f"Number of special tokens: {len(processor.tokenizer.all_special_ids)}")
    print("="*40 + "\n")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    print(f"✓ Model loaded")

    return processor, model


def test_text_only_html_generation(processor, model, device="cuda"):
    """Test HTML generation with text-only input (no image)."""
    print("\n" + "="*80)
    print("TEST 1: Text-only HTML Generation")
    print("="*80)

    # Test prompt that requests HTML output
    prompt = """Generate a simple HTML structure for a personal profile card with name, email, and bio sections."""

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = processor(
        text=[text],
        padding=True,
        return_tensors="pt",
    ).to(device)

    print(f"\nPrompt: {prompt}")
    print(f"Input tokens: {inputs['input_ids'].shape}")

    # Check if HTML tokens are in the vocabulary
    html_tokens = ['<div>', '</div>', '<p>', '</p>', '<html>', '</html>']
    print(f"\nHTML Token IDs in vocabulary:")
    for token in html_tokens:
        token_ids = processor.tokenizer.encode(token, add_special_tokens=False)
        print(f"  '{token}' -> {token_ids}")

    print(f"\nGenerating...")
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,  # Greedy decoding for consistency
            temperature=None,
            top_p=None,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=False,  # Changed to False to allow HTML tokens
        clean_up_tokenization_spaces=False
    )[0]

    print(f"\n" + "-"*80)
    print("GENERATED OUTPUT:")
    print("-"*80)
    print(output_text)
    print("-"*80)

    # Check if HTML tags are present
    html_tag_found = any(tag in output_text for tag in ['<div>', '<html>', '<p>', '<body>', '<head>'])

    if html_tag_found:
        print(f"\n✓ SUCCESS: HTML tags found in output!")
    else:
        print(f"\n✗ ISSUE: No HTML tags found in output!")
        print(f"\nPossible reasons:")
        print(f"  1. Model wasn't trained on HTML generation tasks")
        print(f"  2. Prompt doesn't strongly trigger HTML generation")
        print(f"  3. Generation parameters need adjustment")
        print(f"  4. Tokenizer issue (run verify_html_tokens.py)")

    return html_tag_found


def test_image_to_html_generation(processor, model, image_path=None, device="cuda"):
    """Test HTML generation from an image (screenshot to code task)."""
    print("\n" + "="*80)
    print("TEST 2: Image-to-HTML Generation")
    print("="*80)

    if image_path is None or not os.path.exists(image_path):
        print("Note: This test requires an image. Skipping if no image available.")
        print("To test with an image:")
        print("  1. Save your screenshot to a file")
        print("  2. Pass the path via image_path parameter")
        print("  3. Run again")
        return None

    # Load the image
    print(f"Loading image from: {image_path}")
    try:
        image = Image.open(image_path)
        print(f"✓ Image loaded successfully: {image.size}")
    except Exception as e:
        print(f"✗ Failed to load image: {e}")
        return None

    # Create prompt for screenshot-to-HTML conversion
    prompt = "Convert this screenshot into HTML code. Generate the complete HTML structure that would recreate this page."

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt",
    ).to(device)

    print(f"\nPrompt: {prompt}")
    print(f"Input tokens: {inputs['input_ids'].shape}")
    print(f"Image tensors: {inputs['pixel_values'].shape if 'pixel_values' in inputs else 'N/A'}")

    print(f"\nGenerating HTML from image...")
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=1024,  # More tokens for HTML generation
            do_sample=False,  # Greedy decoding
            temperature=None,
            top_p=None,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=False,  # Changed to False to allow HTML tokens
        clean_up_tokenization_spaces=False
    )[0]

    print(f"\n" + "-"*80)
    print("GENERATED HTML FROM IMAGE:")
    print("-"*80)
    print(output_text)
    print("-"*80)

    # Check if HTML tags are present
    html_tag_found = any(tag in output_text for tag in ['<div>', '<html>', '<p>', '<body>', '<head>', '<button>', '<a>'])

    if html_tag_found:
        print(f"\n✓ SUCCESS: HTML tags found in image-to-HTML output!")
    else:
        print(f"\n✗ ISSUE: No HTML tags found in image-to-HTML output!")
        print(f"\nPossible reasons:")
        print(f"  1. Model wasn't trained on screenshot-to-HTML tasks")
        print(f"  2. Need more specific prompt")
        print(f"  3. Image quality or format issue")

    return html_tag_found


def test_html_token_ids_directly(processor, model, device="cuda"):
    """Test if model can decode HTML token IDs directly."""
    print("\n" + "="*80)
    print("TEST 3: Direct HTML Token ID Decoding")
    print("="*80)

    # HTML token IDs from training
    html_token_ids = [
        151709,  # <div>
        151710,  # </div>
        151711,  # <p>
        151712,  # </p>
    ]

    print(f"Testing decoding of HTML token IDs...")
    for token_id in html_token_ids:
        decoded = processor.tokenizer.decode([token_id])
        print(f"  Token ID {token_id} -> '{decoded}'")

    # Test if model's embedding for HTML token is trained (non-zero)
    print(f"\nChecking if HTML token embeddings are trained...")
    model_on_cpu = model.cpu() if device == "cuda" else model

    html_token_id = 151709  # <div>
    emb = model_on_cpu.get_input_embeddings().weight[html_token_id]
    norm = emb.norm().item()

    print(f"  <div> token (ID {html_token_id}) embedding norm: {norm:.4f}")

    if norm < 0.01:
        print(f"  ✗ WARNING: Embedding norm is very small, might not be trained")
    else:
        print(f"  ✓ Embedding appears to be trained (non-zero)")

    if device == "cuda":
        model.cuda()


def main():
    # Configuration
    model_path = "/scratch3/len091/vision2code/trainingScript/qwen3vl-flash-attn/output/whitelist/checkpoint-300/merge_test"
    image_path = "/home/len091/scratch/vision2code/inference/gui2codeInference/inference/benchmark/cc_hard_extracted/row_000/screenshot.png"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("="*80)
    print("HTML GENERATION INFERENCE TEST")
    print("="*80)
    print(f"Model: {model_path}")
    print(f"Image: {image_path}")
    print(f"Device: {device}")
    print("="*80)

    # Load model
    processor, model = load_model(model_path, device)

    # Run tests
    test_html_token_ids_directly(processor, model, device)
    test1_result = test_text_only_html_generation(processor, model, device)
    test2_result = test_image_to_html_generation(processor, model, image_path, device)

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)

    if test1_result:
        print("✓ Model can generate HTML tags")
        print("\nIf your actual inference doesn't work:")
        print("  1. Check you're using the same model path")
        print("  2. Verify your inference code loads processor correctly")
        print("  3. Check generation parameters (temperature, top_p, etc.)")
        print("  4. Ensure prompt clearly requests HTML output")
    else:
        print("✗ Model is NOT generating HTML tags")
        print("\nRecommended actions:")
        print("  1. Run scripts/verify_html_tokens.py to check tokenizer")
        print("  2. Verify model was trained on HTML generation tasks")
        print("  3. Check training logs to ensure HTML tokens were used")
        print("  4. Try different prompts that strongly trigger HTML")

    print("="*80)


if __name__ == "__main__":
    main()
