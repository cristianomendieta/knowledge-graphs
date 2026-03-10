#!/usr/bin/env python3
"""
Run a KG embedding baseline on the IEEE-CIS Fraud Detection dataset.

Usage:
    python scripts/run_baseline.py --model TransE --epochs 100
    python scripts/run_baseline.py --model RotatE --epochs 50 --sample 50000
    python scripts/run_baseline.py --model ComplEx --dim 128

Available models: TransE, RotatE, ComplEx, DistMult
"""

import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_dataset
from src.kg_builder import build_triples, create_triples_factory, split_data
from src.train_baseline import train_model, print_results, save_results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train KGE baseline on IEEE-CIS Financial KG"
    )
    parser.add_argument(
        "--model", type=str, default="TransE",
        choices=["TransE", "RotatE", "ComplEx", "DistMult"],
        help="KGE model to train (default: TransE)",
    )
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="Number of training epochs (default: 100)",
    )
    parser.add_argument(
        "--dim", type=int, default=64,
        help="Embedding dimension (default: 64)",
    )
    parser.add_argument(
        "--lr", type=float, default=0.001,
        help="Learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=256,
        help="Batch size (default: 256)",
    )
    parser.add_argument(
        "--data-dir", type=str, default="data",
        help="Path to data directory (default: data)",
    )
    parser.add_argument(
        "--sample", type=int, default=None,
        help="Subsample N transactions for quick experiments",
    )
    parser.add_argument(
        "--output-dir", type=str, default="results",
        help="Directory to save results (default: results)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("IEEE-CIS → Knowledge Graph → Link Prediction")
    print("=" * 60)

    # Step 1: Load data
    print("\n[1/4] Loading IEEE-CIS dataset...")
    df = load_dataset(args.data_dir, sample_size=args.sample)

    # Step 2: Build KG
    print("\n[2/4] Building Knowledge Graph triples...")
    triples = build_triples(df)
    tf = create_triples_factory(triples)

    # Step 3: Split
    print("\n[3/4] Splitting into train/val/test...")
    training, validation, testing = split_data(tf)

    # Step 4: Train and evaluate
    print(f"\n[4/4] Training {args.model}...")
    result = train_model(
        model_name=args.model,
        training=training,
        validation=validation,
        testing=testing,
        epochs=args.epochs,
        embedding_dim=args.dim,
        learning_rate=args.lr,
        batch_size=args.batch_size,
    )

    metrics = print_results(result)
    save_results(args.model, metrics, args.output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
