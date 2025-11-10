#!/usr/bin/env python3
"""
Test script for optimized unlikelihood loss implementation
"""

import torch
import sys
sys.path.insert(0, 'src')

from loss.unlikelihood_loss import UnlikelihoodTrainingLoss, HybridAntiRepetitionLoss

def test_unlikelihood_loss():
    """Test basic unlikelihood loss functionality"""
    print("=" * 80)
    print("Testing UnlikelihoodTrainingLoss")
    print("=" * 80)

    # Set random seed for reproducibility
    torch.manual_seed(42)

    # Create small test data
    batch_size = 2
    seq_len = 128
    vocab_size = 1000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create synthetic data
    logits = torch.randn(batch_size, seq_len, vocab_size, device=device, requires_grad=True)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

    # Set some positions to IGNORE_INDEX to test masking
    labels[:, :10] = -100

    # Create loss module with parameters matching training config
    loss_fn = UnlikelihoodTrainingLoss(
        alpha=1.5,
        ngram_size=6,
        sequence_ngram_alpha=0.5,
        use_sequence_level=True,
        history_window=30,
        token_level_weight=1.0,
    ).to(device)

    print(f"\nInput shapes:")
    print(f"  logits: {logits.shape}")
    print(f"  labels: {labels.shape}")
    print(f"  input_ids: {input_ids.shape}")

    # Compute loss
    print("\nComputing loss...")
    try:
        loss = loss_fn(logits, labels, input_ids)
        print(f"✓ Loss computed successfully: {loss.item():.4f}")

        # Test backward pass
        print("\nTesting backward pass...")
        loss.backward()
        print(f"✓ Backward pass successful")
        print(f"  Gradient norm: {logits.grad.norm().item():.4f}")

    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True


def test_hybrid_loss():
    """Test hybrid anti-repetition loss"""
    print("\n" + "=" * 80)
    print("Testing HybridAntiRepetitionLoss")
    print("=" * 80)

    # Set random seed
    torch.manual_seed(42)

    # Create small test data
    batch_size = 2
    seq_len = 128
    vocab_size = 1000
    hidden_dim = 512

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create synthetic data
    logits = torch.randn(batch_size, seq_len, vocab_size, device=device, requires_grad=True)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    hidden_states = torch.randn(batch_size, seq_len, hidden_dim, device=device, requires_grad=True)

    # Set some positions to IGNORE_INDEX
    labels[:, :10] = -100

    # Create hybrid loss with training config parameters
    loss_fn = HybridAntiRepetitionLoss(
        unlikelihood_weight=1.5,
        contrastive_weight=0.5,
        entropy_weight=0.03,
        unlikelihood_ngram=6,
        unlikelihood_history=30,
    ).to(device)

    print(f"\nInput shapes:")
    print(f"  logits: {logits.shape}")
    print(f"  labels: {labels.shape}")
    print(f"  input_ids: {input_ids.shape}")
    print(f"  hidden_states: {hidden_states.shape}")

    # Compute loss
    print("\nComputing hybrid loss...")
    try:
        loss = loss_fn(logits, labels, input_ids, hidden_states)
        print(f"✓ Loss computed successfully: {loss.item():.4f}")

        # Test backward pass
        print("\nTesting backward pass...")
        loss.backward()
        print(f"✓ Backward pass successful")
        print(f"  Logits gradient norm: {logits.grad.norm().item():.4f}")
        print(f"  Hidden gradient norm: {hidden_states.grad.norm().item():.4f}")

    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True


def test_memory_usage():
    """Test memory usage with larger batch"""
    print("\n" + "=" * 80)
    print("Testing Memory Usage (larger batch)")
    print("=" * 80)

    if not torch.cuda.is_available():
        print("CUDA not available, skipping memory test")
        return True

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    # Test with batch size matching training config
    batch_size = 2
    seq_len = 512  # Smaller than full 2048 for quick test
    vocab_size = 152064  # Qwen vocab size

    print(f"\nTest configuration:")
    print(f"  batch_size: {batch_size}")
    print(f"  seq_len: {seq_len}")
    print(f"  vocab_size: {vocab_size}")

    # Create test data
    torch.manual_seed(42)
    logits = torch.randn(batch_size, seq_len, vocab_size, device=device, requires_grad=True)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    labels[:, :10] = -100

    initial_memory = torch.cuda.memory_allocated() / 1024**3  # GB
    print(f"\nInitial GPU memory: {initial_memory:.2f} GB")

    # Create loss
    loss_fn = UnlikelihoodTrainingLoss(
        alpha=1.5,
        ngram_size=6,
        use_sequence_level=True,
        history_window=30,
    ).to(device)

    try:
        # Forward pass
        loss = loss_fn(logits, labels, input_ids)
        forward_memory = torch.cuda.memory_allocated() / 1024**3
        print(f"After forward pass: {forward_memory:.2f} GB (+{forward_memory - initial_memory:.2f} GB)")

        # Backward pass
        loss.backward()
        backward_memory = torch.cuda.memory_allocated() / 1024**3
        print(f"After backward pass: {backward_memory:.2f} GB (+{backward_memory - initial_memory:.2f} GB)")

        peak_memory = torch.cuda.max_memory_allocated() / 1024**3
        print(f"\nPeak GPU memory: {peak_memory:.2f} GB")

        print(f"✓ Memory test passed")
        return True

    except RuntimeError as e:
        if "out of memory" in str(e):
            print(f"✗ Out of memory error: {e}")
            return False
        else:
            raise


if __name__ == "__main__":
    print("Testing Optimized Unlikelihood Loss Implementation\n")

    all_passed = True

    # Run tests
    all_passed &= test_unlikelihood_loss()
    all_passed &= test_hybrid_loss()
    all_passed &= test_memory_usage()

    # Summary
    print("\n" + "=" * 80)
    if all_passed:
        print("✓ All tests passed!")
    else:
        print("✗ Some tests failed")
    print("=" * 80)

    sys.exit(0 if all_passed else 1)
