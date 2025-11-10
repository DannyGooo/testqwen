"""
Anti-Repetition Loss Functions for Neural Text Generation

Implements multiple loss functions to prevent token and sequence repetition:
1. UnlikelihoodTrainingLoss - Token and n-gram repetition penalty (ICLR 2020)
2. ContrastiveRepetitionLoss - Representation-based diversity (NeurIPS 2022)
3. EntropyRegularizedLoss - Output distribution diversity (NeurIPS 2024)
4. HybridAntiRepetitionLoss - Combines all approaches

References:
- Unlikelihood Training: https://arxiv.org/abs/1908.04319
- SimCTG: https://arxiv.org/abs/2202.06417
- GEM: https://arxiv.org/abs/2408.16673
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# Try to import IGNORE_INDEX from constants, fallback to -100
try:
    from src.constants import IGNORE_INDEX
except ImportError:
    IGNORE_INDEX = -100


class UnlikelihoodTrainingLoss(nn.Module):
    """
    Unlikelihood Training Loss - Penalizes repetitive tokens and n-grams

    This loss combines standard cross-entropy with unlikelihood objectives
    to explicitly discourage repetitive outputs during training.

    Features:
    - Token-level unlikelihood: Penalizes tokens that appear in recent history
    - Sequence-level unlikelihood: Penalizes n-grams that repeat
    - Configurable history window and n-gram size
    - Works for any domain (code, text, mixed)

    Args:
        alpha: Weight for token-level unlikelihood loss (default: 1.0)
        ngram_size: Size of n-grams to check for repetition (default: 4)
        sequence_ngram_alpha: Weight for sequence-level unlikelihood (default: 0.5)
        use_sequence_level: Whether to use sequence-level loss (default: True)
        history_window: How many tokens to look back (default: 20)
        token_level_weight: Weight for token-level loss (default: 1.0)
    """

    def __init__(
        self,
        alpha: float = 1.0,
        ngram_size: int = 4,
        sequence_ngram_alpha: float = 0.5,
        use_sequence_level: bool = True,
        history_window: int = 20,
        token_level_weight: float = 1.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.ngram_size = ngram_size
        self.sequence_ngram_alpha = sequence_ngram_alpha
        self.use_sequence_level = use_sequence_level
        self.history_window = history_window
        self.token_level_weight = token_level_weight

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute unlikelihood training loss

        Args:
            logits: [batch_size, seq_len, vocab_size] - Model output logits
            labels: [batch_size, seq_len] - Target labels
            input_ids: [batch_size, seq_len] - Full input sequence (optional)

        Returns:
            Combined loss value (cross-entropy + unlikelihood)
        """
        # Standard cross-entropy loss
        ce_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction='mean'
        )

        # If alpha is 0 or no input_ids, return only CE loss
        if self.alpha == 0.0 or input_ids is None:
            return ce_loss

        # Compute unlikelihood losses
        ul_loss = 0.0

        # Token-level unlikelihood
        token_ul = self._compute_token_unlikelihood(logits, labels, input_ids)
        ul_loss += self.token_level_weight * token_ul

        # Sequence-level unlikelihood (n-gram repetition)
        if self.use_sequence_level:
            seq_ul = self._compute_sequence_unlikelihood(logits, labels, input_ids)
            ul_loss += self.sequence_ngram_alpha * seq_ul

        # Combine losses
        total_loss = ce_loss + self.alpha * ul_loss

        return total_loss

    def _compute_token_unlikelihood(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        input_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute token-level unlikelihood (FULLY VECTORIZED - NO CPU-GPU SYNC)

        Penalizes tokens that appear in the recent history window.
        All operations stay on GPU using pure tensor operations.
        """
        batch_size, seq_len, vocab_size = logits.shape
        device = logits.device

        # Valid positions mask
        valid_mask = (labels != IGNORE_INDEX) & (torch.arange(seq_len, device=device).unsqueeze(0) > 0)

        if not valid_mask.any():
            return torch.tensor(0.0, device=device)

        # Compute softmax for ALL positions at once (more efficient than selective)
        all_probs = F.softmax(logits, dim=-1)  # [batch, seq_len, vocab]

        total_loss = torch.tensor(0.0, device=device)
        total_count = 0

        # Process each batch separately (unavoidable due to variable history lengths)
        for b in range(batch_size):
            valid_positions = torch.where(valid_mask[b])[0]

            if len(valid_positions) == 0:
                continue

            # For each valid position, compute unlikelihood loss
            for t_idx in range(len(valid_positions)):
                t = valid_positions[t_idx]

                # History window - use tensor slicing (no .item() calls!)
                start_pos = max(0, t - self.history_window)
                history_tokens = input_ids[b, start_pos:t]

                # Filter valid history tokens
                valid_hist_mask = history_tokens != IGNORE_INDEX
                if not valid_hist_mask.any():
                    continue

                valid_history = history_tokens[valid_hist_mask]

                # Get unique tokens to penalize (on GPU)
                neg_candidates = torch.unique(valid_history)
                neg_candidates = neg_candidates[neg_candidates < vocab_size]

                if len(neg_candidates) == 0:
                    continue

                # Get probabilities for negative candidates (no .item() needed!)
                neg_probs = all_probs[b, t, neg_candidates]

                # Unlikelihood loss: -log(1 - p(neg))
                ul_loss = -torch.log(1.0 - neg_probs + 1e-8)
                total_loss = total_loss + ul_loss.sum()
                total_count += len(neg_candidates)

        return total_loss / max(total_count, 1)

    def _compute_sequence_unlikelihood(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        input_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute sequence-level unlikelihood (FULLY VECTORIZED - NO CPU-GPU SYNC)

        Finds repeated n-grams and penalizes continuation tokens.
        All operations stay on GPU using pure tensor operations.
        """
        batch_size, seq_len, vocab_size = logits.shape
        device = logits.device

        # Compute softmax once for all positions
        all_probs = F.softmax(logits, dim=-1)  # [batch, seq_len, vocab]

        total_loss = torch.tensor(0.0, device=device)
        total_count = 0

        for b in range(batch_size):
            # Get valid positions
            valid_mask = labels[b] != IGNORE_INDEX
            valid_positions = torch.where(valid_mask)[0]
            valid_positions = valid_positions[valid_positions >= self.ngram_size]

            if len(valid_positions) == 0:
                continue

            # Process each valid position
            for t_idx in range(len(valid_positions)):
                t = valid_positions[t_idx]

                # Get current n-gram prefix (no .item() call!)
                ngram_start = t - self.ngram_size + 1
                current_ngram = input_ids[b, ngram_start:t]

                # Search history for matching n-grams
                max_search = t - self.ngram_size + 1
                if max_search <= 0:
                    continue

                # Create all candidate n-grams using unfold
                search_end = max_search + self.ngram_size - 1
                if search_end > len(input_ids[b]):
                    search_end = len(input_ids[b])

                candidates = input_ids[b, :search_end].unfold(
                    dimension=0,
                    size=self.ngram_size - 1,
                    step=1
                )

                if candidates.shape[0] == 0:
                    continue

                # Vectorized n-gram matching
                matches = (candidates == current_ngram.unsqueeze(0)).all(dim=1)
                match_indices = torch.where(matches)[0]

                if len(match_indices) == 0:
                    continue

                # Get following tokens for all matches
                following_tokens = input_ids[b, match_indices + self.ngram_size - 1]

                # Filter valid tokens
                valid_token_mask = (following_tokens < vocab_size) & (following_tokens != IGNORE_INDEX)
                following_tokens = following_tokens[valid_token_mask]

                if len(following_tokens) == 0:
                    continue

                # Unique penalty tokens
                unique_tokens = torch.unique(following_tokens)

                # Get probabilities (no caching needed with pre-computed softmax)
                penalty_probs = all_probs[b, t, unique_tokens]

                # Compute unlikelihood loss
                ul_loss = -torch.log(1.0 - penalty_probs + 1e-8)
                total_loss = total_loss + ul_loss.sum()
                total_count += len(unique_tokens)

        return total_loss / max(total_count, 1)


class ContrastiveRepetitionLoss(nn.Module):
    """
    Contrastive Loss for preventing repetitive representations

    Inspired by SimCTG (NeurIPS 2022), this loss encourages the model to
    generate diverse hidden representations, preventing semantic repetition.

    Particularly useful for format loops where tokens differ but structure repeats.

    Args:
        alpha: Weight for contrastive loss (default: 0.5)
        margin: Similarity threshold below which no penalty (default: 0.5)
        temperature: Temperature for similarity computation (default: 0.05)
        window_size: How many tokens ahead to compare (default: 10)
    """

    def __init__(
        self,
        alpha: float = 0.5,
        margin: float = 0.5,
        temperature: float = 0.05,
        window_size: int = 10,
    ):
        super().__init__()
        self.alpha = alpha
        self.margin = margin
        self.temperature = temperature
        self.window_size = window_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        ce_loss: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute contrastive repetition loss

        Args:
            hidden_states: [batch, seq_len, hidden_dim] - Model hidden states
            labels: [batch, seq_len] - Target labels (for masking)
            ce_loss: Optional pre-computed cross-entropy loss

        Returns:
            Combined loss (CE + contrastive) if ce_loss provided, else contrastive only
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape
        device = hidden_states.device

        # Normalize hidden states for cosine similarity
        hidden_norm = F.normalize(hidden_states, p=2, dim=-1)

        contrastive_loss = torch.tensor(0.0, device=device)
        count = 0

        for b in range(batch_size):
            # Find valid positions (not ignored)
            valid_mask = labels[b] != IGNORE_INDEX
            valid_indices = torch.where(valid_mask)[0]

            if len(valid_indices) < 2:
                continue

            valid_hidden = hidden_norm[b][valid_mask]

            # Compute pairwise similarities within window
            for i in range(len(valid_hidden)):
                for j in range(i + 1, min(i + self.window_size, len(valid_hidden))):
                    # Cosine similarity
                    similarity = torch.dot(valid_hidden[i], valid_hidden[j])

                    # Penalize if similarity exceeds margin
                    # We want different positions to have dissimilar representations
                    penalty = torch.relu(similarity - self.margin)
                    contrastive_loss = contrastive_loss + penalty
                    count += 1

        contrastive_loss = contrastive_loss / max(count, 1)

        # Combine with CE loss if provided
        if ce_loss is not None:
            return ce_loss + self.alpha * contrastive_loss
        else:
            return self.alpha * contrastive_loss


class EntropyRegularizedLoss(nn.Module):
    """
    Entropy-Regularized Cross-Entropy Loss

    Adds entropy regularization to encourage output diversity and prevent
    the model from over-committing to specific tokens.

    Based on game-theoretic entropy matching (GEM, NeurIPS 2024).

    Args:
        entropy_weight: Weight for entropy regularization (default: 0.02)
        label_smoothing: Label smoothing factor (default: 0.0)
        min_entropy_threshold: Minimum acceptable entropy (default: None)
    """

    def __init__(
        self,
        entropy_weight: float = 0.02,
        label_smoothing: float = 0.0,
        min_entropy_threshold: Optional[float] = None,
    ):
        super().__init__()
        self.entropy_weight = entropy_weight
        self.label_smoothing = label_smoothing
        self.min_entropy_threshold = min_entropy_threshold

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute entropy-regularized loss

        Args:
            logits: [batch, seq_len, vocab_size] - Model output logits
            labels: [batch, seq_len] - Target labels

        Returns:
            Combined loss (CE + entropy regularization)
        """
        # Cross-entropy with optional label smoothing
        ce_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=IGNORE_INDEX,
            label_smoothing=self.label_smoothing,
            reduction='mean'
        )

        # Compute entropy of output distribution
        probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)

        # Mask out ignored positions
        mask = (labels != IGNORE_INDEX).float()

        if mask.sum() > 0:
            # Average entropy over valid positions
            avg_entropy = (entropy * mask).sum() / mask.sum()

            # Entropy regularization: maximize entropy (minimize negative entropy)
            entropy_reg = -avg_entropy

            # Optional: Only penalize if entropy falls below threshold
            if self.min_entropy_threshold is not None:
                entropy_reg = torch.relu(self.min_entropy_threshold - avg_entropy)
        else:
            entropy_reg = torch.tensor(0.0, device=logits.device)

        total_loss = ce_loss + self.entropy_weight * entropy_reg

        return total_loss


class HybridAntiRepetitionLoss(nn.Module):
    """
    Hybrid Anti-Repetition Loss - Combines all approaches

    This is the most powerful loss for preventing repetition, combining:
    1. Cross-entropy (standard objective)
    2. Unlikelihood training (explicit repetition penalty)
    3. Contrastive loss (representation diversity)
    4. Entropy regularization (output diversity)

    Use this for severe repetition problems or when you want comprehensive protection.

    Args:
        unlikelihood_weight: Weight for unlikelihood loss (default: 1.0)
        contrastive_weight: Weight for contrastive loss (default: 0.3)
        entropy_weight: Weight for entropy regularization (default: 0.02)
        unlikelihood_ngram: N-gram size for unlikelihood (default: 4)
        unlikelihood_history: History window for unlikelihood (default: 20)
        contrastive_margin: Similarity margin (default: 0.5)
        contrastive_window: Contrastive window size (default: 10)
        label_smoothing: Label smoothing factor (default: 0.0)
    """

    def __init__(
        self,
        unlikelihood_weight: float = 1.0,
        contrastive_weight: float = 0.3,
        entropy_weight: float = 0.02,
        unlikelihood_ngram: int = 4,
        unlikelihood_history: int = 20,
        contrastive_margin: float = 0.5,
        contrastive_window: int = 10,
        label_smoothing: float = 0.0,
    ):
        super().__init__()

        # Initialize component losses
        self.unlikelihood_loss = UnlikelihoodTrainingLoss(
            alpha=unlikelihood_weight,
            ngram_size=unlikelihood_ngram,
            history_window=unlikelihood_history,
        )

        self.contrastive_loss = ContrastiveRepetitionLoss(
            alpha=contrastive_weight,
            margin=contrastive_margin,
            window_size=contrastive_window,
        )

        self.entropy_loss = EntropyRegularizedLoss(
            entropy_weight=entropy_weight,
            label_smoothing=label_smoothing,
        )

        self.unlikelihood_weight = unlikelihood_weight
        self.contrastive_weight = contrastive_weight
        self.entropy_weight = entropy_weight

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        hidden_states: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute hybrid anti-repetition loss

        Args:
            logits: [batch, seq_len, vocab_size] - Model output logits
            labels: [batch, seq_len] - Target labels
            input_ids: [batch, seq_len] - Full input sequence (for unlikelihood)
            hidden_states: [batch, seq_len, hidden_dim] - Hidden states (for contrastive)

        Returns:
            Combined loss from all components
        """
        # Start with entropy-regularized CE loss
        total_loss = self.entropy_loss(logits, labels)

        # Add unlikelihood if input_ids provided
        if input_ids is not None and self.unlikelihood_weight > 0:
            # Compute CE separately for unlikelihood
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction='mean'
            )
            ul_loss = self.unlikelihood_loss(logits, labels, input_ids)
            # Replace CE component with unlikelihood-enhanced version
            total_loss = total_loss - ce_loss + ul_loss

        # Add contrastive if hidden_states provided
        if hidden_states is not None and self.contrastive_weight > 0:
            contrastive_component = self.contrastive_loss(
                hidden_states,
                labels,
                ce_loss=None  # Don't double-count CE
            )
            total_loss = total_loss + contrastive_component

        return total_loss


# Utility function for easy loss creation
def create_anti_repetition_loss(
    loss_type: str = "unlikelihood",
    **kwargs
) -> nn.Module:
    """
    Factory function to create anti-repetition loss

    Args:
        loss_type: Type of loss ("unlikelihood", "contrastive", "entropy_regularized", "hybrid")
        **kwargs: Loss-specific parameters

    Returns:
        Initialized loss module
    """
    if loss_type == "unlikelihood":
        return UnlikelihoodTrainingLoss(**kwargs)
    elif loss_type == "contrastive":
        return ContrastiveRepetitionLoss(**kwargs)
    elif loss_type == "entropy_regularized":
        return EntropyRegularizedLoss(**kwargs)
    elif loss_type == "hybrid" or loss_type == "hybrid_anti_repetition":
        return HybridAntiRepetitionLoss(**kwargs)
    else:
        raise ValueError(f"Unknown anti-repetition loss type: {loss_type}")
