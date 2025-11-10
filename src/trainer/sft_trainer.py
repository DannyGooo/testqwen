import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import Trainer
from transformers.trainer import (
    is_sagemaker_mp_enabled,
    get_parameter_names,
    TRAINER_STATE_NAME,
    PREFIX_CHECKPOINT_DIR,
    logger,
    ExportableState,
    SaveStrategy
)
from transformers.pytorch_utils import (
    ALL_LAYERNORM_LAYERS
)
from train.train_utils import get_peft_state_maybe_zero_3, get_peft_state_non_lora_maybe_zero_3
from loss.unlikelihood_loss import (
    UnlikelihoodTrainingLoss,
    ContrastiveRepetitionLoss,
    EntropyRegularizedLoss,
    HybridAntiRepetitionLoss,
)

# Try to import IGNORE_INDEX from constants, fallback to -100
try:
    from constants import IGNORE_INDEX
except ImportError:
    IGNORE_INDEX = -100

def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                print(name, "no ignore status")
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param

class QwenSFTTrainer(Trainer):

    def __init__(self, *args, **kwargs):
        super(QwenSFTTrainer, self).__init__(*args, **kwargs)

        # Initialize custom loss function if specified
        self.custom_loss_fn = None
        if hasattr(self.args, 'loss_type') and self.args.loss_type != "cross_entropy":
            from loss.loss_factory import get_loss_function
            self.custom_loss_fn = get_loss_function(self.args)
            logger.info(f"Using custom loss function: {self.args.loss_type}")

        # Enable hidden states output if using contrastive or hybrid loss
        self.output_hidden_states = False
        if hasattr(self.args, 'loss_type'):
            if self.args.loss_type in ["contrastive", "hybrid", "hybrid_anti_repetition"]:
                self.output_hidden_states = True
                logger.info("Enabled hidden states output for contrastive/hybrid loss")

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Override compute_loss to support custom anti-repetition losses

        This method handles:
        - Standard cross-entropy (default)
        - Unlikelihood training (token + n-gram repetition penalties)
        - Contrastive loss (representation diversity)
        - Entropy regularized loss (output diversity)
        - Hybrid loss (combines all approaches)
        """
        # Use default behavior if no custom loss
        if self.custom_loss_fn is None:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

        # Extract labels before forward pass
        labels = inputs.get("labels")

        # Remove labels from inputs to force model to return logits
        # (when labels are present, model computes loss internally and may not return logits)
        inputs_without_labels = {k: v for k, v in inputs.items() if k != "labels"}

        # Forward pass with optional hidden states
        if self.output_hidden_states:
            # Enable hidden states for contrastive/hybrid losses
            outputs = model(**inputs_without_labels, output_hidden_states=True)
        else:
            outputs = model(**inputs_without_labels)

        # Extract logits
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]

        # Handle causal LM shift (predict next token)
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
        else:
            shift_logits = logits
            shift_labels = None

        # Compute loss based on loss type
        if isinstance(self.custom_loss_fn, UnlikelihoodTrainingLoss):
            # Unlikelihood needs input_ids for checking repetition
            input_ids = inputs.get("input_ids")
            if input_ids is not None:
                shift_input_ids = input_ids[..., :-1].contiguous()
            else:
                shift_input_ids = None

            loss = self.custom_loss_fn(shift_logits, shift_labels, shift_input_ids)

        elif isinstance(self.custom_loss_fn, ContrastiveRepetitionLoss):
            # Contrastive needs hidden states
            if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                # Use last layer hidden states
                hidden_states = outputs.hidden_states[-1]
                shift_hidden = hidden_states[..., :-1, :].contiguous()

                # Compute CE loss first
                ce_loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=IGNORE_INDEX
                )

                # Add contrastive component
                loss = self.custom_loss_fn(shift_hidden, shift_labels, ce_loss=ce_loss)
            else:
                # Fallback to CE if hidden states not available
                logger.warning("Hidden states not available for contrastive loss, using CE instead")
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=IGNORE_INDEX
                )

        elif isinstance(self.custom_loss_fn, HybridAntiRepetitionLoss):
            # Hybrid needs both input_ids and hidden_states
            input_ids = inputs.get("input_ids")
            shift_input_ids = input_ids[..., :-1].contiguous() if input_ids is not None else None

            hidden_states = None
            if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                hidden_states = outputs.hidden_states[-1][..., :-1, :].contiguous()

            loss = self.custom_loss_fn(
                shift_logits,
                shift_labels,
                input_ids=shift_input_ids,
                hidden_states=hidden_states
            )

        else:
            # Default: EntropyRegularizedLoss or other custom losses
            loss = self.custom_loss_fn(shift_logits, shift_labels)

        return (loss, outputs) if return_outputs else loss

    def create_optimizer(self):
        """
        Setup the optimizer.
        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through `optimizers`, or subclass and override this method in a subclass.
        """
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()

        opt_model = self.model

        if self.optimizer is None:
            decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
            decay_parameters = [name for name in decay_parameters if "bias" not in name]
            lr_mapper = {}
            visual_parameters = []
            merger_parameters = []

            if self.args.vision_lr is not None:
                lr_mapper["visual"] = self.args.vision_lr
                visual_parameters = [name for name, _ in opt_model.named_parameters() if "visual" in name and "merger" not in name]
            if self.args.merger_lr is not None:
                lr_mapper["merger"] = self.args.merger_lr
                merger_parameters = [name for name, _ in opt_model.named_parameters() if "merger" in name]

            if len(lr_mapper) > 0:
                special_lr_parameters = merger_parameters + visual_parameters

                optimizer_grouped_parameters = [
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and n not in special_lr_parameters and p.requires_grad)],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n not in special_lr_parameters and p.requires_grad)],
                        "weight_decay": 0.0,
                    },
                ]

                if visual_parameters: 
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in visual_parameters and p.requires_grad)],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.vision_lr,
                            },
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n in visual_parameters and p.requires_grad)],
                                "weight_decay": 0.0,
                                "lr": self.args.vision_lr,
                            },
                        ]
                    )

                if merger_parameters: 
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in merger_parameters and p.requires_grad)],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.merger_lr,
                            },
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n in merger_parameters and p.requires_grad)],
                                "weight_decay": 0.0,
                                "lr": self.args.merger_lr,
                            },
                        ]
                    )
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and p.requires_grad)],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and p.requires_grad)],
                        "weight_decay": 0.0,
                    },
                ]
            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)

            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
            if optimizer_cls.__name__ == "Adam8bit":
                import bitsandbytes

                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()

                skipped = 0
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                        logger.info(f"skipped {module}: {skipped/2**20}M params")
                        manager.register_module_override(module, "weight", {"optim_bits": 32})
                        logger.debug(f"bitsandbytes: will optimize {module} in fp32")
                logger.info(f"skipped: {skipped/2**20}M params")

        return self.optimizer

    def _save_checkpoint(self, model, trial):
        # In all cases, including ddp/dp/deepspeed, self.model is always a reference to the model we
        # want to save except FullyShardedDDP.
        # assert unwrap_model(model) is self.model, "internal model should be a reference to self.model"

        # Save model checkpoint
        if self.args.lora_enable:
            checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

            if self.hp_search_backend is None and trial is None:
                self.store_flos()

            run_dir = self._get_output_dir(trial=trial)
            output_dir = os.path.join(run_dir, checkpoint_folder)
            self.save_model(output_dir, _internal_call=True)
            non_lora_weights = get_peft_state_non_lora_maybe_zero_3(self.model.named_parameters(), require_grad_only=False)
            torch.save(non_lora_weights, os.path.join(output_dir, "non_lora_state_dict.bin"))

            if self.args.save_strategy in [SaveStrategy.STEPS, SaveStrategy.EPOCH] and self.state.best_global_step:
                best_checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.best_global_step}"
                best_checkpoint_dir = os.path.join(run_dir, best_checkpoint_folder)

                if os.path.exists(best_checkpoint_dir):
                    self.state.best_model_checkpoint = best_checkpoint_dir

            if not self.args.save_only_model:
                # Save optimizer and scheduler
                self._save_optimizer_and_scheduler(output_dir)
                self._save_scaler(output_dir)
                # Save RNG state
                self._save_rng_state(output_dir)

            # Save the Trainer state
            if self.args.should_save:
                # Update `ExportableState` callbacks and `TrainerControl` state to where we are currently
                for cb in [
                    cb for cb in self.callback_handler.callbacks + [self.control] if isinstance(cb, ExportableState)
                ]:
                    cb_name = cb.__class__.__name__
                    cb_state = cb.state()
                    if isinstance(self.state.stateful_callbacks[cb_name], list):
                        self.state.stateful_callbacks[cb_name].append(cb_state)
                    else:
                        self.state.stateful_callbacks[cb_name] = cb_state
                self.state.save_to_json(os.path.join(output_dir, TRAINER_STATE_NAME))
                self.model.base_model.config.to_json_file(os.path.join(output_dir, "config.json"))

            if self.args.push_to_hub:
                self._push_from_checkpoint(output_dir)
        else:
            super(QwenSFTTrainer, self)._save_checkpoint(model, trial)

    # def training_step(self, model, inputs, num_items_in_batch):
        
    #     loss = super().training_step(model, inputs, num_items_in_batch)

    #     for name, p in model.named_parameters():
    #         if 'visual' in name and 'lora_' in name:
    #             g = p.grad
    #             if g is None:
    #                 print(f"[NONE] {name}")
    #             else:
    #                 print(f"[GRAD] {name} | norm={g.norm().item():.3e}")
    
    #     return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        labels = inputs.get("labels") if "labels" in inputs else None

        with torch.no_grad():
            outputs = model(**inputs)
            loss = outputs.loss if hasattr(outputs, "loss") else None
            logits = outputs.logits if hasattr(outputs, "logits") else None

        if prediction_loss_only:
            return (loss, None, None)
        return (loss, logits, labels)
