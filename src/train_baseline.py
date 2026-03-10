"""
Train KG embedding baselines using PyKEEN.

Supported models: TransE, RotatE, ComplEx, DistMult
"""

import json
import os
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory


SUPPORTED_MODELS = ["TransE", "RotatE", "ComplEx", "DistMult"]


def train_model(
    model_name: str,
    training: TriplesFactory,
    validation: TriplesFactory,
    testing: TriplesFactory,
    epochs: int = 100,
    embedding_dim: int = 64,
    learning_rate: float = 0.001,
    batch_size: int = 256,
):
    """Train a KGE model using PyKEEN's pipeline.

    Args:
        model_name: One of TransE, RotatE, ComplEx, DistMult.
        training: Training triples.
        validation: Validation triples.
        testing: Test triples.
        epochs: Number of training epochs.
        embedding_dim: Embedding dimension.
        learning_rate: Optimizer learning rate.
        batch_size: Training batch size.

    Returns:
        PyKEEN PipelineResult object.
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Model '{model_name}' not supported. Choose from: {SUPPORTED_MODELS}"
        )

    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"  Epochs: {epochs}, Dim: {embedding_dim}, LR: {learning_rate}")
    print(f"{'='*60}\n")

    result = pipeline(
        training=training,
        validation=validation,
        testing=testing,
        model=model_name,
        model_kwargs={"embedding_dim": embedding_dim},
        optimizer_kwargs={"lr": learning_rate},
        training_kwargs={
            "num_epochs": epochs,
            "batch_size": batch_size,
        },
        evaluation_kwargs={"batch_size": batch_size},
        random_seed=42,
    )

    return result


def print_results(result) -> dict:
    """Print and return key metrics from a PyKEEN pipeline result.

    Returns:
        Dict with metric names and values.
    """
    metrics = result.metric_results.to_dict()

    # Extract the key link prediction metrics (realistic/both)
    key_metrics = {
        "MRR": metrics.get("both", {}).get("realistic", {}).get(
            "inverse_harmonic_mean_rank", None
        ),
        "Hits@1": metrics.get("both", {}).get("realistic", {}).get(
            "hits_at_1", None
        ),
        "Hits@3": metrics.get("both", {}).get("realistic", {}).get(
            "hits_at_3", None
        ),
        "Hits@10": metrics.get("both", {}).get("realistic", {}).get(
            "hits_at_10", None
        ),
    }

    print(f"\n{'='*40}")
    print("Link Prediction Results:")
    print(f"{'='*40}")
    for name, value in key_metrics.items():
        if value is not None:
            print(f"  {name}: {value:.4f}")
        else:
            print(f"  {name}: N/A")

    return key_metrics


def save_results(
    model_name: str,
    metrics: dict,
    output_dir: str = "results",
):
    """Save metrics to a JSON file.

    Args:
        model_name: Name of the model.
        metrics: Dict of metric name → value.
        output_dir: Directory to save results.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{model_name}_results.json")

    with open(output_path, "w") as f:
        json.dump(
            {"model": model_name, "metrics": metrics},
            f,
            indent=2,
        )

    print(f"\nResults saved to {output_path}")
