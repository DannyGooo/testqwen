"""
Qwen Vision-Language Model SFT Training Script

This script implements supervised fine-tuning (SFT) for Qwen vision-language models with LoRA.

Token Addition Strategy:
-----------------------
When new tokens (e.g., HTML structural tokens) are added to the vocabulary:

1. Tokens are added BEFORE LoRA setup to ensure LoRA sees the final vocabulary size
2. Model embeddings are resized via model.resize_token_embeddings(len(tokenizer))
3. Gradient masking is applied to train ONLY the new token embeddings directly in base weights
   - Hooks zero out gradients for existing vocabulary tokens (lines 247-260)
   - Only new tokens (from old_vocab to len(tokenizer)-1) receive gradient updates

4. embed_tokens and lm_head are AUTOMATICALLY EXCLUDED from LoRA target modules
   - This prevents creating conflicting LoRA adapters on layers trained via gradient masking
   - LoRA still adapts all other attention/MLP layers as normal
   - The exclusion happens automatically when tokens_were_added=True (lines 271-277)

5. Extended tokenizer is saved with every checkpoint to preserve vocabulary
   - Critical for model merging: merge script requires matching vocab sizes
   - Validation ensures tokenizer files exist in checkpoints (sft_trainer.py:245-251)

Why not use LoRA for new tokens?
- Direct weight training via gradient masking is simpler and more stable
- Avoids the complexity of merging LoRA adapters on embedding layers
- New token embeddings benefit from full-precision training without adapter overhead

For standard LoRA training WITHOUT token addition:
- Set lora_namespan_exclude explicitly if you want to control which layers get LoRA
- Default behavior includes embed_tokens/lm_head in LoRA target modules
"""

import os
import torch
from peft import LoraConfig, get_peft_model
import ast
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2VLForConditionalGeneration,
    HfArgumentParser,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration
)
from src.trainer import QwenSFTTrainer
from src.dataset import make_supervised_data_module
from src.params import DataArguments, ModelArguments, TrainingArguments
from train.train_utils import get_peft_state_maybe_zero_3, get_peft_state_non_lora_maybe_zero_3, safe_save_model_for_hf_trainer
import pathlib
from liger_kernel.transformers import apply_liger_kernel_to_qwen2_vl, apply_liger_kernel_to_qwen2_5_vl
from monkey_patch_forward import (
    replace_qwen3_with_mixed_modality_forward,
    replace_qwen2_5_with_mixed_modality_forward,
    replace_qwen_2_with_mixed_modality_forward
)
from monkey_patch_vision import replace_qwen2_5_vision

local_rank = None

def rank0_print(*args):
    if local_rank == 0 or local_rank == '0' or local_rank is None:
        print(*args)

def find_target_linear_names(model, num_lora_modules=-1, lora_namespan_exclude=[], verbose=True):
    linear_cls = torch.nn.modules.Linear
    embedding_cls = torch.nn.modules.Embedding
    lora_module_names = []

    for name, module in model.named_modules():
        if any(ex_keyword in name for ex_keyword in lora_namespan_exclude):
            continue
        if isinstance(module, (linear_cls, embedding_cls)):
            lora_module_names.append(name)
    
    if num_lora_modules > 0:
        lora_module_names = lora_module_names[-num_lora_modules:]
    if verbose:
        rank0_print(f"Found {len(lora_module_names)} lora modules: {lora_module_names}")
    return lora_module_names

def set_requires_grad(parameters, requires_grad):
    for p in parameters:
        p.requires_grad = requires_grad

def configure_vision_tower(model, training_args, compute_dtype, device):
    vision_tower = model.visual
    vision_tower.to(dtype=compute_dtype, device=device)

    vision_model_params = model.visual.parameters()
    set_requires_grad(vision_model_params, not training_args.freeze_vision_tower)
    
    # Handle merger specifically
    merger_params = model.visual.merger.parameters()
    set_requires_grad(merger_params, not training_args.freeze_merger)

    if hasattr(model.visual, "deepstack_merger_list"):
        deepstack_merger_list_params = model.visual.deepstack_merger_list.parameters()
        set_requires_grad(deepstack_merger_list_params, not training_args.freeze_merger)

def configure_llm(model, training_args):
    lm_head = model.lm_head.parameters()
    set_requires_grad(lm_head, not training_args.freeze_llm)

    llm_params = model.language_model.parameters()
    set_requires_grad(llm_params, not training_args.freeze_llm)

def unfreeze_topk_layers(model, k_llm: int = 0, k_vis: int = 0):
    if k_llm and hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        for layer in model.language_model.layers[-k_llm:]:
            for p in layer.parameters():
                p.requires_grad = True

    if k_vis and hasattr(model, "visual") and hasattr(model.visual, "blocks"):
        for blk in model.visual.blocks[-k_vis:]:
            for p in blk.parameters():
                p.requires_grad = True


def train():
    global local_rank

    parser = HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments))
    
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    use_liger = training_args.use_liger
    if "Qwen2.5" in model_args.model_id:
        # monkey patch the vision model
        replace_qwen2_5_vision()
        # It monkey patches the forward to handle mixed modality inputs.
        replace_qwen2_5_with_mixed_modality_forward()
        # This is becuase mixed-modality training monkey-patches the model forward method.
        if use_liger:
            apply_liger_kernel_to_qwen2_5_vl()

    elif "Qwen3" in model_args.model_id:
        # It monkey patches the forward to handle mixed modality inputs.
        replace_qwen3_with_mixed_modality_forward()
        # This is becuase mixed-modality training monkey-patches the model forward method.
        if use_liger:
            raise ValueError("Liger is not supported for Qwen3 model.")
    
    else:
        # It monkey patches the forward to handle mixed modality inputs.
        replace_qwen_2_with_mixed_modality_forward()
        # This is becuase mixed-modality training monkey-patches the model forward method.
        if use_liger:
            apply_liger_kernel_to_qwen2_vl()
    
    if data_args.nframes is not None and data_args.fps is not None:
        raise ValueError("You cannot set both `nframes` and `fps` at the same time. Please set only one of them.")

    if training_args.lora_enable and not training_args.freeze_llm:
        raise ValueError("If `lora_enable` is True, `freeze_llm` must also be True.")

    if not training_args.lora_enable:
        assert not training_args.vision_lora, \
            "Error: training_args.lora_enable is not enabled, but training_args.vision_lora is enabled."
        
    if training_args.vision_lora and not training_args.freeze_vision_tower:
        raise ValueError("If `vision_lora` is True, `freeze_vision_tower` must also be True.")

    else:
        if training_args.lora_namespan_exclude is not None:
            training_args.lora_namespan_exclude = ast.literal_eval(training_args.lora_namespan_exclude)
        else:
            training_args.lora_namespan_exclude = []

        if not training_args.vision_lora:
            training_args.lora_namespan_exclude += ["visual"]

    local_rank = training_args.local_rank
    compute_dtype = (torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))

    bnb_model_from_pretrained_args = {}
    if training_args.bits in [4,8]:
        bnb_model_from_pretrained_args.update(dict(
            device_map={"":training_args.device},
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=training_args.bits==4,
                load_in_8bit=training_args.bits==8,
                llm_int8_skip_modules=["visual", "lm_head"],
                llm_int8_threshold=6.0,
                llm_int8_has_fp16_weight=False,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=training_args.double_quant,
                bnb_4bit_quant_type=training_args.quant_type,
            )
        ))

    if "Qwen2.5" in model_args.model_id:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_args.model_id,
            dtype=compute_dtype,
            attn_implementation="flash_attention_2" if not training_args.disable_flash_attn2 else "sdpa", 
            **bnb_model_from_pretrained_args
        )

    elif "Qwen3" in model_args.model_id:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_args.model_id,
            dtype=compute_dtype,
            attn_implementation="flash_attention_2" if not training_args.disable_flash_attn2 else "sdpa",
            **bnb_model_from_pretrained_args
        )
        
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_args.model_id,
            dtype=compute_dtype,
            attn_implementation="flash_attention_2" if not training_args.disable_flash_attn2 else "sdpa", 
            **bnb_model_from_pretrained_args
        )

    model.config.use_cache = False
    model_to_configure = model
    configure_llm(model_to_configure, training_args)
    configure_vision_tower(model_to_configure, training_args, compute_dtype, training_args.device)

    unfreeze_topk_layers(
        model_to_configure,
        k_llm=getattr(training_args, "unfreeze_topk_llm", 0),
        k_vis=getattr(training_args, "unfreeze_topk_vision", 0),
    )

    if training_args.gradient_checkpointing:
        if training_args.vision_lora:
            training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}
        else:
            training_args.gradient_checkpointing_kwargs = {"use_reentrant": True}
        
        model.enable_input_require_grads()

    if training_args.bits in [4,8]:
        model.config.dtype = (torch.float32 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=training_args.gradient_checkpointing, gradient_checkpointing_kwargs=training_args.gradient_checkpointing_kwargs)

    # Load processor and add minimal HTML structural tokens BEFORE LoRA setup
    processor = AutoProcessor.from_pretrained(model_args.model_id)
    tokenizer = processor.tokenizer

    structural_tags = [
        "html", "body", "head", "div", "span", "ul", "ol", "li",
        "section", "header", "footer", "main", "nav",
    ]
    structural_tokens = [tok for tag in structural_tags for tok in (f"<{tag}>", f"</{tag}>")]

    vocab = tokenizer.get_vocab()
    missing_tokens = [tok for tok in structural_tokens if tok not in vocab]

    num_added = tokenizer.add_tokens(missing_tokens) if missing_tokens else 0
    tokens_were_added = num_added > 0
    if num_added:
        rank0_print(f"HTML structural tokens missing in vocab: {missing_tokens[:5]}..." if len(missing_tokens) > 5 else f"HTML structural tokens missing in vocab: {missing_tokens}")
        old_vocab = len(tokenizer) - num_added
        model.resize_token_embeddings(len(tokenizer))
        rank0_print(f"Added {num_added} HTML structural tokens as normal tokens. New vocab size: {len(tokenizer)}")

        # Verify tokens were actually added
        for token in missing_tokens[:3]:  # Check first 3 tokens
            if token in tokenizer.get_vocab():
                rank0_print(f"  ✓ Token '{token}' successfully added to tokenizer")
            else:
                rank0_print(f"  ✗ ERROR: Token '{token}' was not added to tokenizer!")

        # Keep config metadata in sync so downstream merges don't downsize unexpectedly
        model.config.vocab_size = len(tokenizer)
        if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "vocab_size"):
            model.config.text_config.vocab_size = len(tokenizer)

        rank0_print(f"Model config updated: vocab_size = {model.config.vocab_size}")
        rank0_print(f"Tokenizer vocab size: {len(tokenizer)}")
        rank0_print(f"Embedding size: {model.get_input_embeddings().weight.shape[0]}")

        emb = model.get_input_embeddings()
        lmh = model.get_output_embeddings()

        # Only update embeddings for the freshly added tokens
        def mask_old_rows(grad):
            grad[:old_vocab].zero_()
            return grad

        if emb is not None and hasattr(emb, "weight"):
            emb.weight.requires_grad_(True)
            emb.weight.register_hook(mask_old_rows)
            rank0_print(f"Input embeddings: training IDs {old_vocab}-{len(tokenizer)-1}")

        if lmh is not None and hasattr(lmh, "weight") and not torch.equal(emb.weight, lmh.weight):
            lmh.weight.requires_grad_(True)
            lmh.weight.register_hook(mask_old_rows)
            rank0_print(f"Output embeddings: training IDs {old_vocab}-{len(tokenizer)-1}")
    else:
        rank0_print("All structural HTML tokens already covered by the base tokenizer.")

    if training_args.lora_enable:
        lora_namespan_exclude = training_args.lora_namespan_exclude

        # IMPORTANT: When new tokens are added, we train them directly in base weights via gradient masking
        # (see lines 247-260). Therefore, we must EXCLUDE embed_tokens and lm_head from LoRA to avoid
        # creating conflicting adapter weights for the same layers. LoRA will still adapt other layers.
        if tokens_were_added:
            if 'lm_head' not in lora_namespan_exclude:
                lora_namespan_exclude.append('lm_head')
                rank0_print("Excluding 'lm_head' from LoRA (training new tokens via gradient masking)")
            if 'embed_tokens' not in lora_namespan_exclude:
                lora_namespan_exclude.append('embed_tokens')
                rank0_print("Excluding 'embed_tokens' from LoRA (training new tokens via gradient masking)")

        peft_config = LoraConfig(
            r=training_args.lora_rank,
            lora_alpha=training_args.lora_alpha,
            target_modules=find_target_linear_names(model, lora_namespan_exclude=lora_namespan_exclude, num_lora_modules=training_args.num_lora_modules),
            lora_dropout=training_args.lora_dropout,
            bias=training_args.lora_bias
        )
        if training_args.bits == 16:
            if training_args.bf16:
                model.to(torch.bfloat16)
            if training_args.fp16:
                model.to(torch.float16)
        rank0_print("Adding LoRA to the model...")
        model = get_peft_model(model, peft_config)

        # Peft maodel makes vision tower and merger freezed again.
        # Configuring fuction could be called here, but sometimes it does not work properly.
        # So I just made it this way.
        # Need to be fixed in the future.

        if not training_args.freeze_vision_tower:
            for name, param in model.named_parameters():
                if "visual" in name:
                    param.requires_grad = True

        if not training_args.freeze_merger:
            for name, param in model.named_parameters():
                if "merger" in name:
                    param.requires_grad = True

    # Processor and HTML tokens already loaded BEFORE LoRA (see above)
    # This ensures LoRA sees the final vocabulary size

    if training_args.bits in [4, 8]:
        from peft.tuners.lora import LoraLayer
        for name, module in model.named_modules():
            if isinstance(module, LoraLayer):
                if training_args.bf16:
                    module = module.to(torch.bfloat16)
            if 'norm' in name:
                module = module.to(torch.float32)
            
            if 'lm_head' in name or 'embed_tokens' in name:
                if hasattr(module, 'weight'):
                    if training_args.bf16 and module.weight.dtype == torch.float32:
                        module = module.to(torch.bfloat16)

    data_module = make_supervised_data_module(model_id=model_args.model_id,
                                              processor=processor,
                                              data_args=data_args)

    trainer = QwenSFTTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        **data_module
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_state()

    model.config.use_cache = True
    
    if training_args.lora_enable:
        state_dict = get_peft_state_maybe_zero_3(
            model.named_parameters(), training_args.lora_bias
        )

        non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(
            model.named_parameters(), require_grad_only=True
        )

        if local_rank == 0 or local_rank == -1:
            # Save model configuration with correct vocab size
            model.config.save_pretrained(training_args.output_dir)
            model.save_pretrained(training_args.output_dir, state_dict=state_dict)

            # CRITICAL: Save the processor with extended tokenizer
            # This ensures the extended vocabulary is preserved for merging
            processor.save_pretrained(training_args.output_dir)

            # Verify the tokenizer was saved correctly
            saved_tokenizer = processor.tokenizer
            expected_vocab_size = model.config.vocab_size
            actual_vocab_size = len(saved_tokenizer)

            if actual_vocab_size != expected_vocab_size:
                print(f"WARNING: Tokenizer vocab size ({actual_vocab_size}) != model config vocab size ({expected_vocab_size})")
                print("This may cause issues during model merging!")
            else:
                print(f"✓ Tokenizer saved successfully with vocab size: {actual_vocab_size}")

            torch.save(non_lora_state_dict, os.path.join(training_args.output_dir, "non_lora_state_dict.bin"))
    else:
        safe_save_model_for_hf_trainer(trainer, output_dir=training_args.output_dir)



if __name__ == "__main__":
    train()
