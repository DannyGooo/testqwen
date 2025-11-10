from .class_balance_loss import ClassBalancedCrossEntropyLoss, ClassBalancedFocalLoss
from .focal_loss import FocalLossCE
from .unlikelihood_loss import (
    UnlikelihoodTrainingLoss,
    ContrastiveRepetitionLoss,
    EntropyRegularizedLoss,
    HybridAntiRepetitionLoss,
)
import torch.nn as nn

def get_loss_function(training_args, samples_per_class=None):
    
    if training_args.loss_type == "cross_entropy":
        return nn.CrossEntropyLoss()
    
    elif training_args.loss_type == "focal_loss":
        alpha = None if training_args.focal_alpha is None else [float(a) for a in training_args.focal_alpha.split(",")]
        return FocalLossCE(alpha=alpha, gamma=training_args.focal_gamma, reduction="mean")
    
    elif training_args.loss_type == "class_balanced_cross_entropy":
        return ClassBalancedCrossEntropyLoss(samples_per_cls=samples_per_class, beta=training_args.class_balanced_beta, reduction="mean")
    
    elif training_args.loss_type == "class_balanced_focal_loss":
        return ClassBalancedFocalLoss(samples_per_cls=samples_per_class, beta=training_args.class_balanced_beta, gamma=training_args.focal_gamma, reduction="mean")

    # Anti-Repetition Losses
    elif training_args.loss_type == "unlikelihood":
        return UnlikelihoodTrainingLoss(
            alpha=getattr(training_args, 'unlikelihood_alpha', 1.0),
            ngram_size=getattr(training_args, 'unlikelihood_ngram', 4),
            sequence_ngram_alpha=getattr(training_args, 'sequence_ngram_alpha', 0.5),
            use_sequence_level=getattr(training_args, 'use_sequence_unlikelihood', True),
            history_window=getattr(training_args, 'unlikelihood_history_window', 20),
            token_level_weight=getattr(training_args, 'unlikelihood_token_weight', 1.0),
        )

    elif training_args.loss_type == "contrastive":
        return ContrastiveRepetitionLoss(
            alpha=getattr(training_args, 'contrastive_alpha', 0.5),
            margin=getattr(training_args, 'contrastive_margin', 0.5),
            temperature=getattr(training_args, 'contrastive_temperature', 0.05),
            window_size=getattr(training_args, 'contrastive_window', 10),
        )

    elif training_args.loss_type == "entropy_regularized":
        return EntropyRegularizedLoss(
            entropy_weight=getattr(training_args, 'entropy_weight', 0.02),
            label_smoothing=getattr(training_args, 'label_smoothing_factor', 0.0),
            min_entropy_threshold=getattr(training_args, 'min_entropy_threshold', None),
        )

    elif training_args.loss_type == "hybrid_anti_repetition" or training_args.loss_type == "hybrid":
        return HybridAntiRepetitionLoss(
            unlikelihood_weight=getattr(training_args, 'hybrid_unlikelihood_weight', 1.0),
            contrastive_weight=getattr(training_args, 'hybrid_contrastive_weight', 0.3),
            entropy_weight=getattr(training_args, 'hybrid_entropy_weight', 0.02),
            unlikelihood_ngram=getattr(training_args, 'unlikelihood_ngram', 4),
            unlikelihood_history=getattr(training_args, 'unlikelihood_history_window', 20),
            contrastive_margin=getattr(training_args, 'contrastive_margin', 0.5),
            contrastive_window=getattr(training_args, 'contrastive_window', 10),
            label_smoothing=getattr(training_args, 'label_smoothing_factor', 0.0),
        )

    else:
        raise ValueError(f"Unknown loss type: {training_args.loss_type}")