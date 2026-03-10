#!/usr/bin/env python3
"""
End-to-end demo: Synthetic Financial KG → Link Prediction.

Runs the full pipeline with synthetic data — no external downloads needed.

Usage:
    python scripts/run_demo.py
    python scripts/run_demo.py --model RotatE --epochs 50
"""

import argparse
import sys
import os
import random

import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.synthetic_data import generate_synthetic_kg, print_kg_stats
from src.kg_builder import create_triples_factory, split_data
from src.train_baseline import train_model, print_results, save_results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Demo: Synthetic Financial KG → Link Prediction"
    )
    parser.add_argument(
        "--model", type=str, default="TransE",
        choices=["TransE", "RotatE", "ComplEx", "DistMult"],
        help="KGE model to train (default: TransE)",
    )
    parser.add_argument(
        "--epochs", type=int, default=30,
        help="Number of training epochs (default: 30)",
    )
    parser.add_argument(
        "--dim", type=int, default=32,
        help="Embedding dimension (default: 32)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="results",
        help="Directory to save results (default: results)",
    )
    return parser.parse_args()


def remove_fraud_edges(
    triples: list[tuple[str, str, str]],
    fraud_triples: list[tuple[str, str, str]],
    removal_rate: float = 0.3,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Remove a fraction of fraud-related triples to simulate missing links.

    Args:
        triples: All triples in the KG.
        fraud_triples: Triples involved in fraud patterns.
        removal_rate: Fraction of fraud triples to remove.

    Returns:
        (remaining_triples, removed_triples)
    """
    fraud_set = set(map(tuple, fraud_triples))
    fraud_list = list(fraud_set)
    random.seed(42)
    random.shuffle(fraud_list)

    n_remove = max(1, int(len(fraud_list) * removal_rate))
    removed = set(fraud_list[:n_remove])

    remaining = [t for t in triples if tuple(t) not in removed]

    print(f"\nFraud link removal:")
    print(f"  Total fraud triples:   {len(fraud_set)}")
    print(f"  Removed for testing:   {len(removed)}")
    print(f"  Remaining in graph:    {len(remaining)}")

    return remaining, list(removed)


def main():
    args = parse_args()

    print("=" * 60)
    print("  DEMO: Synthetic Financial KG → Link Prediction")
    print("=" * 60)

    # Step 1: Generate synthetic KG
    print("\n[1/5] Generating synthetic financial KG...")
    result = generate_synthetic_kg()
    print_kg_stats(result)

    # Step 2: Remove some fraud edges
    print("[2/5] Simulating missing links (removing fraud edges)...")
    remaining_triples, removed_triples = remove_fraud_edges(
        result.triples, result.fraud_triples, removal_rate=0.3
    )

    # Step 3: Build PyKEEN triples factory and split
    print("\n[3/5] Building KG and splitting train/val/test...")
    tf = create_triples_factory(remaining_triples)
    training, validation, testing = split_data(tf)

    # Step 4: Train model
    print(f"\n[4/5] Training {args.model} (epochs={args.epochs}, dim={args.dim})...")
    pipeline_result = train_model(
        model_name=args.model,
        training=training,
        validation=validation,
        testing=testing,
        epochs=args.epochs,
        embedding_dim=args.dim,
        learning_rate=0.01,
        batch_size=128,
    )

    # Step 5: Evaluate
    print(f"\n[5/5] Evaluating...")
    metrics = print_results(pipeline_result)
    save_results(f"demo_{args.model}", metrics, args.output_dir)

    # --- Fraud link recovery report ---
    print(f"\n{'='*60}")
    print("  FRAUD LINK RECOVERY REPORT")
    print(f"{'='*60}")
    print(f"\nRemoved {len(removed_triples)} fraud-related triples.")
    print("These are the hidden links the model should ideally recover:\n")

    model = pipeline_result.model
    for i, (h, r, t) in enumerate(removed_triples[:10]):  # Show up to 10
        print(f"  [{i+1}] ({h}, {r}, {t})")

    print(f"\nModel achieved MRR={metrics.get('MRR', 'N/A')}")
    if metrics.get("MRR") and metrics["MRR"] > 0.1:
        print("The model shows some ability to predict missing links.")
    else:
        print("Low MRR — try more epochs, a different model, or larger embeddings.")

    print(f"\n{'='*60}")
    print("  Demo complete! Next steps:")
    print("  1. Try different models: --model RotatE, ComplEx, DistMult")
    print("  2. Increase epochs: --epochs 100")
    print("  3. Download real data and run: python scripts/run_baseline.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
