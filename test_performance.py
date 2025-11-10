#!/usr/bin/env python3
"""
Performance test for fixed unlikelihood loss
"""

import torch
import time
import sys
sys.path.insert(0, 'src')

from loss.unlikelihood_loss import UnlikelihoodTrainingLoss, HybridAntiRepetitionLoss

def test_performance():
    """Test iteration speed with realistic settings"""
    print("=" * 80)
    print("Performance Test - Realistic Training Scenario")
    print("=" * 80)

    if not torch.cuda.is_available():
        print("CUDA not available, cannot test performance")
        return

    device = torch.device("cuda")
    torch.cuda.empty_cache()

    # Realistic training configuration
    batch_size = 2  # Per device
    seq_len = 1024  # Reduced from 2048 for faster testing
    vocab_size = 152064  # Qwen vocab

    print(f"\nConfiguration:")
    print(f"  Batch size: {batch_size}")
    print(f"  Sequence length: {seq_len}")
    print(f"  Vocab size: {vocab_size}")
    print(f"  History window: 30")
    print(f"  N-gram size: 6")

    # Create realistic data
    torch.manual_seed(42)
    logits = torch.randn(batch_size, seq_len, vocab_size, device=device, requires_grad=True)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

    # Set first 50 tokens to IGNORE (like prompts)
    labels[:, :50] = -100

    # Create loss with training config
    loss_fn = UnlikelihoodTrainingLoss(
        alpha=1.5,
        ngram_size=6,
        sequence_ngram_alpha=0.5,
        use_sequence_level=True,
        history_window=30,
        token_level_weight=1.0,
    ).to(device)

    print("\n" + "-" * 80)
    print("Running warmup iteration...")
    print("-" * 80)

    # Warmup
    torch.cuda.synchronize()
    _ = loss_fn(logits, labels, input_ids)
    torch.cuda.synchronize()

    print("\n" + "-" * 80)
    print("Running timed iterations...")
    print("-" * 80)

    # Timed runs
    times = []
    num_iterations = 5

    for i in range(num_iterations):
        # Clear gradients
        if logits.grad is not None:
            logits.grad.zero_()

        torch.cuda.synchronize()
        start = time.time()

        # Forward pass
        loss = loss_fn(logits, labels, input_ids)

        # Backward pass
        loss.backward()

        torch.cuda.synchronize()
        elapsed = time.time() - start

        times.append(elapsed)
        print(f"  Iteration {i+1}: {elapsed:.3f}s (loss: {loss.item():.4f})")

    avg_time = sum(times) / len(times)
    print("\n" + "-" * 80)
    print(f"Average time per iteration: {avg_time:.3f}s")
    print("-" * 80)

    # Memory usage
    memory_allocated = torch.cuda.memory_allocated() / 1024**3
    peak_memory = torch.cuda.max_memory_allocated() / 1024**3
    print(f"\nGPU Memory:")
    print(f"  Current: {memory_allocated:.2f} GB")
    print(f"  Peak: {peak_memory:.2f} GB")

    # Estimate total training time
    total_iterations = 693  # From error log
    estimated_hours = (total_iterations * avg_time) / 3600
    print(f"\nEstimated total training time: {estimated_hours:.1f} hours")

    # Assessment
    print("\n" + "=" * 80)
    if avg_time < 10:
        print("✓ Performance is GOOD")
    elif avg_time < 30:
        print("⚠ Performance is ACCEPTABLE but could be better")
    else:
        print("✗ Performance is POOR - still too slow")

    print("=" * 80)


if __name__ == "__main__":
    test_performance()
