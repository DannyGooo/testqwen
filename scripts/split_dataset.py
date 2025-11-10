#!/usr/bin/env python3
"""
Dataset Splitting Script for COCO WebDataset
Splits the training dataset into train/validation sets to enable validation monitoring
and prevent overfitting during fine-tuning.
"""

import json
import random
import argparse
from pathlib import Path
from typing import Dict, List


def split_dataset(
    input_path: str,
    output_train_path: str,
    output_val_path: str,
    val_ratio: float = 0.1,
    seed: int = 42
) -> None:
    """
    Split a JSON dataset into training and validation sets.

    Args:
        input_path: Path to input JSON file
        output_train_path: Path to save training split
        output_val_path: Path to save validation split
        val_ratio: Fraction of data to use for validation (default: 0.1 = 10%)
        seed: Random seed for reproducibility
    """
    # Set random seed for reproducibility
    random.seed(seed)

    print(f"Loading dataset from: {input_path}")
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Handle both list and dict formats
    if isinstance(data, dict):
        # If it's a dict with a key containing the samples, find it
        possible_keys = ['samples', 'data', 'conversations', 'instances']
        samples = None
        for key in possible_keys:
            if key in data:
                samples = data[key]
                break

        if samples is None:
            # If no known key, assume the dict itself is the structure we need
            # and we should keep it as-is
            print("Warning: Dataset is a dict without known keys. Treating entire dict as single unit.")
            samples = [data]
    else:
        samples = data

    total_samples = len(samples)
    print(f"Total samples: {total_samples}")

    # Shuffle the samples
    shuffled_samples = samples.copy()
    random.shuffle(shuffled_samples)

    # Calculate split point
    val_size = int(total_samples * val_ratio)
    train_size = total_samples - val_size

    print(f"Splitting into:")
    print(f"  - Training: {train_size} samples ({(1-val_ratio)*100:.1f}%)")
    print(f"  - Validation: {val_size} samples ({val_ratio*100:.1f}%)")

    # Split the data
    train_samples = shuffled_samples[:train_size]
    val_samples = shuffled_samples[train_size:]

    # Save training set
    print(f"Saving training set to: {output_train_path}")
    with open(output_train_path, 'w', encoding='utf-8') as f:
        json.dump(train_samples, f, ensure_ascii=False, indent=2)

    # Save validation set
    print(f"Saving validation set to: {output_val_path}")
    with open(output_val_path, 'w', encoding='utf-8') as f:
        json.dump(val_samples, f, ensure_ascii=False, indent=2)

    print(f"\nDataset split complete!")
    print(f"  - Training samples: {len(train_samples)}")
    print(f"  - Validation samples: {len(val_samples)}")


def main():
    parser = argparse.ArgumentParser(
        description='Split dataset into training and validation sets'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to input JSON dataset file'
    )
    parser.add_argument(
        '--output-train',
        type=str,
        default=None,
        help='Path to save training split (default: input_train.json)'
    )
    parser.add_argument(
        '--output-val',
        type=str,
        default=None,
        help='Path to save validation split (default: input_val.json)'
    )
    parser.add_argument(
        '--val-ratio',
        type=float,
        default=0.1,
        help='Validation set ratio (default: 0.1 = 10%%)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )

    args = parser.parse_args()

    # Generate default output paths if not provided
    input_path = Path(args.input)
    if args.output_train is None:
        args.output_train = str(input_path.parent / f"{input_path.stem}_train.json")
    if args.output_val is None:
        args.output_val = str(input_path.parent / f"{input_path.stem}_val.json")

    split_dataset(
        input_path=args.input,
        output_train_path=args.output_train,
        output_val_path=args.output_val,
        val_ratio=args.val_ratio,
        seed=args.seed
    )


if __name__ == '__main__':
    main()
