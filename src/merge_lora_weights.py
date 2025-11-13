import argparse
from utils import get_model_name_from_path, load_pretrained_model

def merge_lora(args):
    model_name = get_model_name_from_path(args.model_path)
    print(f"Merging LoRA weights from: {args.model_path}")
    print(f"Base model: {args.model_base}")
    print(f"Save path: {args.save_model_path}")
    print("-" * 60)

    processor, model = load_pretrained_model(model_path=args.model_path, model_base=args.model_base,
                                             model_name=model_name, device_map='cpu')

    # Final validation before saving
    print("\n" + "="*60)
    print("Final Validation Before Saving:")
    model_vocab_size = model.get_input_embeddings().weight.shape[0]
    tokenizer_vocab_size = len(processor.tokenizer)
    config_vocab_size = model.config.vocab_size

    print(f"  Model embedding size: {model_vocab_size}")
    print(f"  Tokenizer vocab size: {tokenizer_vocab_size}")
    print(f"  Config vocab_size:    {config_vocab_size}")

    if model_vocab_size != tokenizer_vocab_size:
        print(f"\n⚠️  WARNING: Model embeddings ({model_vocab_size}) != tokenizer vocab ({tokenizer_vocab_size})")
        print("   The merged model may have runtime errors!")
        response = input("   Continue anyway? (y/N): ")
        if response.lower() != 'y':
            print("   Aborting merge operation.")
            return

    if config_vocab_size != tokenizer_vocab_size:
        print(f"\n⚠️  Updating config.vocab_size from {config_vocab_size} to {tokenizer_vocab_size}")
        model.config.vocab_size = tokenizer_vocab_size
        if hasattr(model.config, 'text_config') and hasattr(model.config.text_config, 'vocab_size'):
            model.config.text_config.vocab_size = tokenizer_vocab_size

    print(f"\n✓ Saving merged model to: {args.save_model_path}")
    model.save_pretrained(args.save_model_path, safe_serialization=args.safe_serialization)
    processor.save_pretrained(args.save_model_path)

    print(f"✓ Model and processor saved successfully!")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, required=True)
    parser.add_argument("--save-model-path", type=str, required=True)
    parser.add_argument("--safe-serialization", action='store_true')

    args = parser.parse_args()

    merge_lora(args)