from pathlib import Path
from peft import PeftModel
import torch
from transformers import (
    BitsAndBytesConfig, 
    Qwen2VLForConditionalGeneration, 
    AutoProcessor, 
    AutoConfig, 
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration
)
import warnings
import os
import json
import importlib
import inspect
from types import ModuleType
from typing import Callable, List

def disable_torch_init():
    """
    Disable the redundant torch default initialization to accelerate model creation.
    """
    setattr(torch.nn.Linear, "reset_parameters", lambda self: None)
    setattr(torch.nn.LayerNorm, "reset_parameters", lambda self: None)

# This code is borrowed from LLaVA
def load_pretrained_model(model_path, model_base, model_name, load_8bit=False, load_4bit=False, 
                          device_map="auto", device="cuda", use_flash_attn=False, **kwargs):
    kwargs = {"device_map": device_map}
    
    if device != "cuda":
        kwargs['device_map'] = {"":device}
    
    if load_8bit:
        kwargs['load_in_8bit'] = True
    elif load_4bit:
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        kwargs['torch_dtype'] = torch.float16

    if use_flash_attn:
        kwargs['_attn_implementation'] = 'flash_attention_2'

    if is_lora_model(model_path) and model_base is None:
        warnings.warn('There is `lora` in model name but no `model_base` is provided. If you are loading a LoRA model, please provide the `model_base` argument.')
    if is_lora_model(model_path) and model_base is not None:
        lora_cfg_pretrained = AutoConfig.from_pretrained(model_path)
        if hasattr(lora_cfg_pretrained, 'quantization_config'):
            del lora_cfg_pretrained.quantization_config

        # CRITICAL: Load processor from LoRA checkpoint (must have extended vocab if tokens were added)
        # DO NOT fall back to base model processor as it will cause vocabulary mismatch errors
        import os
        processor_path = model_path
        # Check if processor files exist in the LoRA checkpoint
        if not os.path.exists(os.path.join(model_path, 'tokenizer_config.json')):
            raise FileNotFoundError(
                f"CRITICAL ERROR: No tokenizer found in LoRA checkpoint at {model_path}\n"
                f"The checkpoint must contain tokenizer files (tokenizer_config.json, tokenizer.json, etc.)\n"
                f"If new tokens were added during training, falling back to base model tokenizer will cause:\n"
                f"  - Vocabulary size mismatch between tokenizer and model embeddings\n"
                f"  - Runtime errors during inference\n"
                f"Solution: Ensure training script saves processor in checkpoints (should be automatic)"
            )

        processor = AutoProcessor.from_pretrained(processor_path)
        print('Loading Qwen2-VL from base model...')
        # Load base model without config to avoid vocab size mismatch
        if "Qwen3" in model_base:
            model = Qwen3VLForConditionalGeneration.from_pretrained(model_base, low_cpu_mem_usage=True, **kwargs)
        elif "Qwen2.5" in model_base:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_base, low_cpu_mem_usage=True, **kwargs)
        else:
            model = Qwen2VLForConditionalGeneration.from_pretrained(model_base, low_cpu_mem_usage=True, **kwargs)

        # Resize embeddings if vocab size differs between base and LoRA models
        token_num, tokem_dim = lora_cfg_pretrained.vocab_size, model.get_input_embeddings().weight.shape[1]
        if model.get_output_embeddings().weight.shape[0] != token_num:
            print(f'Resizing embeddings from {model.get_output_embeddings().weight.shape[0]} to {token_num}...')
            model.resize_token_embeddings(token_num)

        print('Loading additional Qwen2-VL weights...')
        non_lora_trainables = torch.load(os.path.join(model_path, 'non_lora_state_dict.bin'), map_location='cpu')
        non_lora_trainables = {(k[11:] if k.startswith('base_model.') else k): v for k, v in non_lora_trainables.items()}
        if any(k.startswith('model.model.') for k in non_lora_trainables):
            non_lora_trainables = {(k[6:] if k.startswith('model.') else k): v for k, v in non_lora_trainables.items()}
        model.load_state_dict(non_lora_trainables, strict=False)

        # Verify vocabulary sizes match
        model_vocab_size = model.get_input_embeddings().weight.shape[0]
        tokenizer_vocab_size = len(processor.tokenizer)
        config_vocab_size = model.config.vocab_size
        lora_config_vocab_size = lora_cfg_pretrained.vocab_size

        print(f'\n{"="*60}')
        print(f'Vocabulary Size Verification:')
        print(f'  Model embeddings:     {model_vocab_size}')
        print(f'  Tokenizer vocab:      {tokenizer_vocab_size}')
        print(f'  Config vocab_size:    {config_vocab_size}')
        print(f'  LoRA config vocab:    {lora_config_vocab_size}')

        # Critical check: tokenizer must match the target vocab size
        if tokenizer_vocab_size != lora_config_vocab_size:
            tokens_diff = abs(lora_config_vocab_size - tokenizer_vocab_size)
            error_msg = (
                f"\nCRITICAL ERROR: Vocabulary size mismatch!\n"
                f"  Tokenizer vocab size: {tokenizer_vocab_size}\n"
                f"  LoRA config vocab:    {lora_config_vocab_size}\n"
                f"  Difference:           {tokens_diff} tokens\n\n"
                f"This indicates the extended tokenizer was NOT saved with the checkpoint!\n"
            )
            if lora_config_vocab_size > tokenizer_vocab_size:
                error_msg += (
                    f"The model was trained with {tokens_diff} additional tokens (likely HTML structural tokens),\n"
                    f"but the checkpoint is using the base model tokenizer without these tokens.\n"
                )
            error_msg += (
                f"\nThis will cause:\n"
                f"  - Runtime errors during inference (token ID out of bounds)\n"
                f"  - Model unable to generate new tokens\n"
                f"  - Incorrect token embeddings\n\n"
                f"Solution: Use a checkpoint that includes the extended tokenizer, or re-run training."
            )
            raise ValueError(error_msg)

        if model_vocab_size != tokenizer_vocab_size:
            raise ValueError(
                f"Embedding size mismatch! Model has {model_vocab_size} embeddings "
                f"but tokenizer has {tokenizer_vocab_size} tokens. "
                f"This will cause runtime errors during inference."
            )

        if config_vocab_size != tokenizer_vocab_size:
            print(f'  ⚠️  Warning: Config vocab_size ({config_vocab_size}) != tokenizer ({tokenizer_vocab_size})')
            print(f'      Updating config.vocab_size to match tokenizer...')
            model.config.vocab_size = tokenizer_vocab_size

            # Also update text_config.vocab_size if it exists (for Qwen2.5-VL and Qwen3-VL)
            if hasattr(model.config, 'text_config') and hasattr(model.config.text_config, 'vocab_size'):
                if model.config.text_config.vocab_size != tokenizer_vocab_size:
                    print(f'      Also updating text_config.vocab_size: {model.config.text_config.vocab_size} -> {tokenizer_vocab_size}')
                    model.config.text_config.vocab_size = tokenizer_vocab_size

        print(f'  ✓ All vocabulary sizes validated!')
        print(f'{"="*60}\n')
    
        print('Loading LoRA weights...')
        model = PeftModel.from_pretrained(model, model_path)

        print('Merging LoRA weights...')
        model = model.merge_and_unload()

        print('Model Loaded!!!')

    else:
        print(f"Loading model from {model_path} as a standard model. Adapter files were not found, so it can't be merged")
        config_path = Path(model_path) / 'config.json'
        with open(config_path, 'r') as f:
            config = json.load(f)

        processor = AutoProcessor.from_pretrained(model_path)
        
        architecture = config.get("architectures", [None])[0]
        if "Qwen3" in architecture:
            model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
        elif "Qwen2_5" in architecture:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
        else:
            model = Qwen2VLForConditionalGeneration.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)

    return processor, model

def is_lora_model(model_path: str | Path) -> bool:
    """
    Check if a model directory contains LoRA adapter files.
    
    Args:
        model_path: Path to the model directory
        
    Returns:
        bool: True if the directory contains LoRA adapter files
    """
    model_dir = Path(model_path)
    return (model_dir / 'adapter_config.json').exists() and (model_dir / 'adapter_model.safetensors').exists()

def get_model_name_from_path(model_path):
    model_path = model_path.strip("/")
    model_paths = model_path.split("/")
    if model_paths[-1].startswith('checkpoint-'):
        return model_paths[-2] + "_" + model_paths[-1]
    else:
        return model_paths[-1]
    
def load_reward_funcs(
    module_path: str = "train.reward_funcs",
    *,
    name_pred = lambda n: n.endswith("_reward"),
    obj_pred  = lambda o: callable(o),
    keep_order: bool = True
) -> List[Callable]:

    mod: ModuleType = importlib.import_module(module_path)
    
    members = inspect.getmembers(mod, predicate=obj_pred)

    reward_funcs = [(n, o) for n, o in members if name_pred(n)]

    if keep_order:
        reward_funcs.sort(key=lambda pair: inspect.getsourcelines(pair[1])[1])

    return [o for _, o in reward_funcs]