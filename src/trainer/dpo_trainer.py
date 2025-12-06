import os
import torch
from torch import nn
from typing import Union
import torch.nn.functional as F

from transformers.trainer import (
    TRAINER_STATE_NAME,
    PREFIX_CHECKPOINT_DIR,
)
from trl import DPOTrainer
from trl.trainer.utils import pad_to_length, flush_left, selective_log_softmax
from train.train_utils import get_peft_state_non_lora_maybe_zero_3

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

class QwenDPOTrainer(DPOTrainer):

    def __init__(self, processing_class, *args, **kwargs):
        super(QwenDPOTrainer, self).__init__(processing_class=processing_class, *args, **kwargs)
        self.processor = processing_class

    def _prepare_dataset(
        self,
        dataset,
        processing_class,
        args,
        dataset_name
    ):
        return dataset

    @staticmethod
    def concatenated_inputs(
        batch: dict[str, Union[list, torch.LongTensor]], padding_value: int
    ) -> dict[str, torch.LongTensor]:

        concatenated_batch = {}

        concatenated_batch['prompt_input_ids'] = torch.cat([batch["prompt_input_ids"], batch["prompt_input_ids"]], dim=0)
        concatenated_batch['prompt_attention_mask'] = torch.cat([batch["prompt_attention_mask"], batch["prompt_attention_mask"]], dim=0)

        if 'pixel_values' in batch:
            concatenated_batch['pixel_values'] = torch.cat([batch["pixel_values"], batch["pixel_values"]], dim=0)
            concatenated_batch['image_grid_thw'] = torch.cat([batch["image_grid_thw"], batch["image_grid_thw"]], dim=0)

        if 'pixel_values_videos' in batch:
            concatenated_batch['pixel_values_videos'] = torch.cat(
                [batch["pixel_values_videos"], batch["pixel_values_videos"]], dim=0
            )
            concatenated_batch['video_grid_thw'] = torch.cat(
                [batch["video_grid_thw"], batch["video_grid_thw"]], dim=0
            )

        if 'second_grid_ts' in batch:
            concatenated_batch['second_grid_ts'] = torch.cat(
                [batch["second_grid_ts"], batch["second_grid_ts"]], dim=0
            )

        max_completion_length = max(batch["chosen_input_ids"].shape[1], batch["rejected_input_ids"].shape[1])

        concatenated_batch['completion_input_ids'] = torch.cat(
            (
                pad_to_length(batch["chosen_input_ids"], max_completion_length, pad_value=padding_value),
                pad_to_length(batch["rejected_input_ids"], max_completion_length, pad_value=padding_value),
            ),
        )

        concatenated_batch['completion_attention_mask'] = torch.cat(
            (
                pad_to_length(batch["chosen_attention_mask"], max_completion_length, pad_value=0),
                pad_to_length(batch["rejected_attention_mask"], max_completion_length, pad_value=0),
            ),
        )

        return concatenated_batch
    

    def concatenated_forward(self, model: nn.Module, batch: dict[str, Union[list, torch.LongTensor]], is_ref_model: bool = False):

        num_examples = batch['prompt_input_ids'].shape[0]
        
        concatenated_batch = self.concatenated_inputs(batch, padding_value=self.padding_value)

        model_kwargs = {}

        if self.aux_loss_enabled:
            model_kwargs['output_router_logits'] = True

        # Add image/video values to model kwargs
        if 'pixel_values' in batch:
            model_kwargs['pixel_values'] = concatenated_batch['pixel_values']
            model_kwargs['image_grid_thw'] = concatenated_batch['image_grid_thw']
        if 'pixel_values_videos' in batch:
            model_kwargs['pixel_values_videos'] = concatenated_batch['pixel_values_videos']
            model_kwargs['video_grid_thw'] = concatenated_batch['video_grid_thw']
        if 'second_grid_ts' in batch:
            model_kwargs['second_grid_ts'] = concatenated_batch['second_grid_ts']

        prompt_input_ids = concatenated_batch["prompt_input_ids"]
        prompt_attention_mask = concatenated_batch["prompt_attention_mask"]
        completion_input_ids = concatenated_batch["completion_input_ids"]
        completion_attention_mask = concatenated_batch["completion_attention_mask"]
        
        input_ids = torch.cat((prompt_input_ids, completion_input_ids), dim=1)
        attention_mask = torch.cat((prompt_attention_mask, completion_attention_mask), dim=1)
        loss_mask = torch.cat(
            (torch.zeros_like(prompt_attention_mask), completion_attention_mask), dim=1
        )

        # Flush left to reduce the memory usage
        # [[0, 0, x, x, x, x],  ->  [[x, x, x, x],
        #  [0, x, x, x, 0, 0]]       [x, x, x, 0]]
        attention_mask = attention_mask.to(torch.int64)  # Convert bool to int for CUDA argmax compatibility
        attention_mask, input_ids, loss_mask = flush_left(attention_mask, input_ids, loss_mask)

        model_kwargs["attention_mask"] = attention_mask

        outputs = model(input_ids, **model_kwargs)
        logits = outputs.logits

        labels = torch.roll(input_ids, shifts=-1, dims=1)
        loss_mask = torch.roll(loss_mask, shifts=-1, dims=1).bool()

        if logits.shape[:2] != labels.shape[:2]:
            # for llava, the returned logits include the image tokens (placed before the text tokens)
            seq_len = labels.shape[1]
            logits = logits[:, -seq_len:]

        # Compute the log probabilities of the labels
        labels[~loss_mask] = 0  # dummy token; we'll ignore the losses on these tokens later
        per_token_logps = selective_log_softmax(logits, labels)
        per_token_logps[~loss_mask] = 0
        per_token_logps = torch.roll(per_token_logps, shifts=1, dims=1)

        all_logps = per_token_logps.sum(-1)

        output = {}

        if self.use_weighting:
            with torch.no_grad():
                # Eq (2) of the WPO paper: https://huggingface.co/papers/2406.11827
                # Memory-efficient chunked computation to avoid OOM with long sequences
                # Process one batch element at a time instead of materializing full [batch, seq, vocab] tensor
                all_weights_list = []

                for i in range(logits.shape[0]):
                    # Process single batch element: [1, seq_len, vocab_size]
                    batch_logits = logits[i:i+1]

                    # Compute logsumexp(2 * log_softmax(x)) efficiently
                    # log_softmax(x) = x - logsumexp(x, dim=-1, keepdim=True)
                    # logsumexp(2 * log_softmax(x)) = logsumexp(2*x - 2*logsumexp(x))
                    log_norm = torch.logsumexp(batch_logits, dim=-1, keepdim=True)  # [1, seq, 1]
                    # weights_factor = logsumexp(2 * (batch_logits - log_norm))
                    weights_factor = torch.logsumexp(2 * (batch_logits - log_norm), dim=-1)  # [1, seq]

                    per_token_adjusted = per_token_logps[i:i+1] - weights_factor
                    weight = (per_token_adjusted * loss_mask[i:i+1]).sum(-1) / loss_mask[i:i+1].sum(-1).clamp(min=1e-8)
                    all_weights_list.append(weight)

                all_weights = torch.cat(all_weights_list, dim=0)
                chosen_weights = all_weights[:num_examples]
                rejected_weights = all_weights[num_examples:]
                output["policy_weights"] = torch.clamp(torch.exp(chosen_weights + rejected_weights), max=1)

        if self.args.rpo_alpha is not None:
            # Only use the chosen logits for the RPO loss
            chosen_logits = logits[:num_examples]
            chosen_labels = labels[:num_examples]

            # Compute the log probabilities of the labels
            output["nll_loss"] = F.cross_entropy(
                torch.flatten(chosen_logits, end_dim=1), torch.flatten(chosen_labels, end_dim=1), ignore_index=0
            )

        if self.loss_type == "ipo":
            all_logps = all_logps / loss_mask.sum(-1)

        elif self.loss_type == "ipo_divergence":
            # Divergence-Masked IPO: Focus loss on tokens after divergence point
            # This is useful for HTML generation where repetition loops start mid-sequence
            chosen_ids = batch["chosen_input_ids"]      # [batch, seq_len1]
            rejected_ids = batch["rejected_input_ids"]  # [batch, seq_len2]

            # Pad to same length for comparison
            max_len = max(chosen_ids.shape[1], rejected_ids.shape[1])
            chosen_padded = pad_to_length(chosen_ids, max_len, self.padding_value)
            rejected_padded = pad_to_length(rejected_ids, max_len, self.padding_value)

            # Find first divergence point per example
            mismatch = (chosen_padded != rejected_padded)  # [batch, max_len]

            # Handle edge case: if completely different (divergence at 0), use full weight
            # argmax returns 0 for both "no match" and "match at position 0"
            # Check if first tokens match to distinguish
            has_common_prefix = (chosen_padded[:, 0] == rejected_padded[:, 0])
            divergence_idx = mismatch.float().argmax(dim=1)  # First mismatch index

            # Create position mask: 1.0 for tokens at/after divergence, configurable weight before
            positions = torch.arange(max_len, device=chosen_ids.device).unsqueeze(0)
            divergence_mask = (positions >= divergence_idx.unsqueeze(1)).float()

            # For samples with no common prefix, set all weights to 1.0
            divergence_mask = torch.where(
                (~has_common_prefix).unsqueeze(1).expand_as(divergence_mask),
                torch.ones_like(divergence_mask),
                divergence_mask
            )

            # Apply configurable weighting: pre-divergence gets reduced weight
            weight_before = getattr(self.args, 'divergence_weight_before', 0.1)
            divergence_weights = weight_before + (1.0 - weight_before) * divergence_mask

            # Duplicate for chosen and rejected (concatenated in batch)
            divergence_weights = torch.cat([divergence_weights, divergence_weights], dim=0)

            # Align with per_token_logps shape (may differ due to flush_left and prompt tokens)
            completion_len = per_token_logps.shape[1]
            if divergence_weights.shape[1] != completion_len:
                if divergence_weights.shape[1] > completion_len:
                    divergence_weights = divergence_weights[:, :completion_len]
                else:
                    divergence_weights = pad_to_length(divergence_weights, completion_len, pad_value=1.0)

            # Apply weighted normalization
            weighted_logps = per_token_logps * divergence_weights
            weighted_mask = loss_mask.float() * divergence_weights
            all_logps = weighted_logps.sum(-1) / weighted_mask.sum(-1).clamp(min=1e-8)

        output["chosen_logps"] = all_logps[:num_examples]
        output["rejected_logps"] = all_logps[num_examples:]
        output["mean_chosen_logits"] = logits[:num_examples][loss_mask[:num_examples]].mean()
        output["mean_rejected_logits"] = logits[num_examples:][loss_mask[num_examples:]].mean()

        if self.aux_loss_enabled:
            output["aux_loss"] = outputs.aux_loss

        return output


    def _save_checkpoint(self, model, trial):
        if self.args.lora_enable:
            checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

            if self.hp_search_backend is None and trial is None:
                self.store_flos()

            run_dir = self._get_output_dir(trial=trial)
            output_dir = os.path.join(run_dir, checkpoint_folder)

            self.save_model(output_dir, _internal_call=True)

            non_lora_weights = get_peft_state_non_lora_maybe_zero_3(self.model.named_parameters(), require_grad_only=False)
            torch.save(non_lora_weights, os.path.join(output_dir, "non_lora_state_dict.bin"))

            if not self.args.save_only_model:
                # Save optimizer and scheduler
                self._save_optimizer_and_scheduler(output_dir)
                # Save RNG state
                self._save_rng_state(output_dir)

            # Save the Trainer state
            if self.args.should_save:
                # Update the `TrainerControl` state to where we are currently
                self.state.stateful_callbacks["TrainerControl"] = self.control.state()
                self.state.save_to_json(os.path.join(output_dir, TRAINER_STATE_NAME))
                self.model.base_model.config.to_json_file(os.path.join(output_dir, "config.json"))

            if self.args.push_to_hub:
                self._push_from_checkpoint(output_dir)

            # Maybe delete some older checkpoints.
            if self.args.should_save:
                # Solely rely on numerical checkpoint id for rotation.
                # mtime is not reliable especially on some fuse fs in cloud environments.
                self._rotate_checkpoints(use_mtime=False, output_dir=run_dir)

        else:
            super(QwenDPOTrainer, self)._save_checkpoint(model, trial)