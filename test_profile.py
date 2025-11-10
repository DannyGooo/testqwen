#!/usr/bin/env python3
"""
Profile which loss component is slow
"""

import torch
import time
import sys
sys.path.insert(0, 'src')

from loss.unlikelihood_loss import UnlikelihoodTrainingLoss

def profile_loss_components():
    """Profile each component separately"""
    print("=" * 80)
    print("Profiling Loss Components")
    print("=" * 80)

    device = torch.device("cuda")
    batch_size = 2
    seq_len = 1024
    vocab_size = 152064

    # Create data
    torch.manual_seed(42)
    logits = torch.randn(batch_size, seq_len, vocab_size, device=device, requires_grad=True)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    labels[:, :50] = -100

    # Test 1: Just cross-entropy
    print("\n1. Cross-Entropy Loss Only:")
    loss_fn = UnlikelihoodTrainingLoss(alpha=0.0).to(device)

    torch.cuda.synchronize()
    start = time.time()
    loss = loss_fn(logits, labels, input_ids)
    loss.backward()
    torch.cuda.synchronize()
    ce_time = time.time() - start
    print(f"   Time: {ce_time:.3f}s")

    # Test 2: Token-level only
    print("\n2. Token-Level Unlikelihood:")
    logits.grad = None
    loss_fn = UnlikelihoodTrainingLoss(
        alpha=1.5,
        use_sequence_level=False,
        history_window=30,
    ).to(device)

    torch.cuda.synchronize()
    start = time.time()
    loss = loss_fn(logits, labels, input_ids)
    loss.backward()
    torch.cuda.synchronize()
    token_time = time.time() - start
    print(f"   Time: {token_time:.3f}s")
    print(f"   Overhead vs CE: {token_time - ce_time:.3f}s")

    # Test 3: Sequence-level only
    print("\n3. Sequence-Level Unlikelihood:")
    logits.grad = None
    loss_fn = UnlikelihoodTrainingLoss(
        alpha=1.5,
        token_level_weight=0.0,  # Disable token-level
        use_sequence_level=True,
        ngram_size=6,
    ).to(device)

    torch.cuda.synchronize()
    start = time.time()
    loss = loss_fn(logits, labels, input_ids)
    loss.backward()
    torch.cuda.synchronize()
    seq_time = time.time() - start
    print(f"   Time: {seq_time:.3f}s")
    print(f"   Overhead vs CE: {seq_time - ce_time:.3f}s")

    # Test 4: Both components
    print("\n4. Both Token + Sequence Level:")
    logits.grad = None
    loss_fn = UnlikelihoodTrainingLoss(
        alpha=1.5,
        use_sequence_level=True,
        history_window=30,
        ngram_size=6,
    ).to(device)

    torch.cuda.synchronize()
    start = time.time()
    loss = loss_fn(logits, labels, input_ids)
    loss.backward()
    torch.cuda.synchronize()
    both_time = time.time() - start
    print(f"   Time: {both_time:.3f}s")
    print(f"   Overhead vs CE: {both_time - ce_time:.3f}s")

    # Summary
    print("\n" + "=" * 80)
    print("Summary:")
    print(f"  Cross-entropy baseline: {ce_time:.3f}s")
    print(f"  Token-level overhead: +{token_time - ce_time:.3f}s")
    print(f"  Sequence-level overhead: +{seq_time - ce_time:.3f}s")
    print(f"  Combined overhead: +{both_time - ce_time:.3f}s")
    print("=" * 80)

    # Recommendation
    if seq_time > token_time * 2:
        print("\n⚠ RECOMMENDATION: Disable sequence-level unlikelihood")
        print("   It's significantly slower than token-level")
        print("   Set: --use_sequence_unlikelihood False")


if __name__ == "__main__":
    profile_loss_components()
