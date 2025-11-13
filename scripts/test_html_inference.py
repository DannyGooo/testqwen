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

STRUCTURAL_HTML_TAGS = [
    "html",
    "body",
    "head",
    "div",
    "span",
    "ul",
    "ol",
    "li",
    "section",
    "header",
    "footer",
    "main",
    "nav",
]
STRUCTURAL_HTML_TOKENS = [
    token for tag in STRUCTURAL_HTML_TAGS for token in (f"<{tag}>", f"</{tag}>")
]
OPTIONAL_HTML_TOKENS = ["<p>", "</p>"]


def inspect_html_tokens(tokenizer):
    """Print a detailed report of structural HTML token coverage."""
    vocab = tokenizer.get_vocab()

    def describe_token(token):
        token_id = vocab.get(token)
        in_vocab = token_id is not None
        is_special = in_vocab and token_id in tokenizer.all_special_ids
        status = "✓" if in_vocab else "✗"
        print(
            f"  {status} '{token}': ID={token_id}, In Vocab={in_vocab}, Is Special={is_special}"
        )
        return token_id if in_vocab else None, int(in_vocab)

    print("\n=== HTML Token Verification ===")
    structural_ids = {}
    structural_hits = 0
    for token in STRUCTURAL_HTML_TOKENS:
        token_id, hit = describe_token(token)
        structural_ids[token] = token_id
        structural_hits += hit

    print(
        f"\nStructural HTML tokens found: {structural_hits}/{len(STRUCTURAL_HTML_TOKENS)}"
    )

    # if OPTIONAL_HTML_TOKENS:
    #     print("\nOptional HTML tokens:")
    #     for token in OPTIONAL_HTML_TOKENS:
    #         describe_token(token)

    print(f"\nTotal vocab size: {len(tokenizer)}")
    print(f"Number of special tokens: {len(tokenizer.all_special_ids)}")
    print("=" * 40 + "\n")

    return structural_ids

def load_model(model_path, device="cuda"):
    """Load the merged model and processor."""
    print(f"Loading model from: {model_path}")

    processor = AutoProcessor.from_pretrained(model_path)
    print(f"✓ Processor loaded (vocab size: {len(processor.tokenizer)})")

    structural_ids = inspect_html_tokens(processor.tokenizer)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    print(f"✓ Model loaded")

    return processor, model, structural_ids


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
    html_tokens = STRUCTURAL_HTML_TOKENS[:6]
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

    # Save output to HTML file
    output_file = "text_only.html"
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(output_text)
        print(f"\n✓ Output saved to: {output_file}")
    except Exception as e:
        print(f"\n✗ Failed to save output to {output_file}: {e}")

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
    # prompt = "Convert this screenshot into HTML code. Generate the complete HTML structure that would recreate this page."
    # prompt = "You are an expert web developer who specializes in HTML and CSS. Given a screenshot of a reference webpage, build a pixel-perfect single-page app using only HTML and CSS.\n\n- Make sure the app looks exactly like the screenshot.\n- Pay close attention to background color, text color, font size, font family, padding, margin, border, etc. Match the colors, layouts, and sizes exactly.\n- Use the exact text from the screenshot.\n- Do not add comments in the code such as \"<!-- Add other navigation links as needed -->\" and \"<!-- ... other news items ... -->\" in place of writing the full code. WRITE THE FULL CODE.\n- Repeat elements as needed to match the screenshot. For example, if there are 15 items, the code should have 15 items. DO NOT LEAVE comments like \"<!-- Repeat for each news item -->\" or bad things will happen.\n- For images, use placeholder images from https://placehold.co like https://placehold.co/300x200 so that the placeholder can replaced with the image later.\n\nDeliver only the file contents (HTML with embedded <style>).\nDo not include markdown \"```\" or \"```html\" at the start or end."
    prompt = "<image>\nYou are an expert web developer who specializes in HTML and CSS. Given a screenshot of a reference webpage, build a pixel-perfect single-page app using only HTML and CSS.\n\n- Make sure the app looks exactly like the screenshot.\n- Pay close attention to background color, text color, font size, font family, padding, margin, border, etc. Match the colors, layouts, and sizes exactly.\n- Use the exact text from the screenshot.\n- Do not add comments in the code such as \"<!-- Add other navigation links as needed -->\" and \"<!-- ... other news items ... -->\" in place of writing the full code. WRITE THE FULL CODE.\n- Repeat elements as needed to match the screenshot. For example, if there are 15 items, the code should have 15 items. DO NOT LEAVE comments like \"<!-- Repeat for each news item -->\" or bad things will happen.\n- For images, use placeholder images from https://placehold.co like https://placehold.co/300x200 so that the placeholder can replaced with the image later.\n\nDeliver only the file contents (HTML with embedded <style>).\nDo not include markdown \"```\" or \"```html\" at the start or end."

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
            max_new_tokens=8064,  # More tokens for HTML generation
            do_sample=False,  # Greedy decoding
            temperature=None,
            top_p=None,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    # output_text = processor.batch_decode(
    #     generated_ids_trimmed,
    #     skip_special_tokens=False,  # Changed to False to allow HTML tokens
    #     clean_up_tokenization_spaces=False
    # )[0]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,  # Changed to False to allow HTML tokens
        clean_up_tokenization_spaces=False
    )[0]

    print(f"\n" + "-"*80)
    print("GENERATED HTML FROM IMAGE:")
    print("-"*80)
    print(output_text)
    print("-"*80)

    # Save output to HTML file
    output_file = "image_to_html.html"
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(output_text)
        print(f"\n✓ Output saved to: {output_file}")
    except Exception as e:
        print(f"\n✗ Failed to save output to {output_file}: {e}")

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


def test_html_token_ids_directly(processor, model, structural_token_ids, device="cuda"):
    """Test if model can decode HTML token IDs directly."""
    print("\n" + "="*80)
    print("TEST 3: Direct HTML Token ID Decoding")
    print("="*80)

    available_tokens = {token: idx for token, idx in structural_token_ids.items() if idx is not None}
    if not available_tokens:
        print("No structural HTML tokens found in tokenizer. Skipping direct ID test.")
        return

    print(f"Testing decoding of HTML token IDs...")
    for token, token_id in available_tokens.items():
        decoded = processor.tokenizer.decode([token_id])
        print(f"  Token ID {token_id} ({token}) -> '{decoded}'")

    # Test if model's embedding for HTML token is trained (non-zero)
    print(f"\nChecking if HTML token embeddings are trained...")
    model_on_cpu = model.cpu() if device == "cuda" else model

    sample_token, sample_token_id = next(iter(available_tokens.items()))
    emb = model_on_cpu.get_input_embeddings().weight[sample_token_id]
    norm = emb.norm().item()

    print(f"  {sample_token} token (ID {sample_token_id}) embedding norm: {norm:.4f}")

    if norm < 0.01:
        print(f"  ✗ WARNING: Embedding norm is very small, might not be trained")
    else:
        print(f"  ✓ Embedding appears to be trained (non-zero)")

    if device == "cuda":
        model.cuda()


def main():
    # Configuration
    # model_path = "output/whitelist2/checkpoint-1100/merge_test"
    # model_path = "output/whitelist2/checkpoint-300/merge_test"
    # model_path = "output/whitelist/checkpoint-300/merge_test"
    # model_path = "output/whitelist_LLMHeader-embed/checkpoint-300"
    model_path="/home/len091/scratch/vision2code/trainingScript/qwen3vl-flash-attn/output/whitelist4/checkpoint-3300/merge_test"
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
    processor, model, structural_token_ids = load_model(model_path, device)

    # Run tests
    test_html_token_ids_directly(processor, model, structural_token_ids, device)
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
