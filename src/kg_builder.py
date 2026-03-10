"""
Convert IEEE-CIS tabular data into Knowledge Graph triples.

KG Schema:
  Entity types: Transaction, Card, EmailDomain, ProductType, Address, DeviceType
  Relation types: paid_with, from_email, to_email, for_product, from_address,
                  used_from, used_on
"""

import numpy as np
import pandas as pd
from pykeen.triples import TriplesFactory


# Each tuple: (head_col, relation_name, tail_col, tail_prefix)
# head is always Transaction (TransactionID)
TRANSACTION_RELATIONS = [
    ("TransactionID", "paid_with", "card1", "card_"),
    ("TransactionID", "from_email", "P_emaildomain", ""),
    ("TransactionID", "to_email", "R_emaildomain", ""),
    ("TransactionID", "for_product", "ProductCD", "product_"),
    ("TransactionID", "from_address", "addr1", "addr_"),
]

# Derived relations: Card → other entities (extracted from co-occurrence)
CARD_RELATIONS = [
    ("card1", "used_from", "addr1", "card_", "addr_"),
    ("card1", "used_on", "DeviceType", "card_", "device_"),
]


def build_triples(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    """Extract KG triples from the merged IEEE-CIS DataFrame.

    Args:
        df: Merged DataFrame from data_loader.load_dataset()

    Returns:
        List of (head, relation, tail) string tuples.
    """
    triples = []

    # Transaction-centric triples
    for _, row in df.iterrows():
        txn_id = f"txn_{int(row['TransactionID'])}"

        for head_col, rel, tail_col, prefix in TRANSACTION_RELATIONS:
            tail_val = row[tail_col]
            if pd.notna(tail_val):
                tail_entity = f"{prefix}{tail_val}"
                triples.append((txn_id, rel, tail_entity))

    # Card-level derived triples (deduplicated)
    card_triples_set = set()
    for _, row in df.iterrows():
        for head_col, rel, tail_col, h_prefix, t_prefix in CARD_RELATIONS:
            head_val = row[head_col]
            tail_val = row[tail_col]
            if pd.notna(head_val) and pd.notna(tail_val):
                h = f"{h_prefix}{head_val}"
                t = f"{t_prefix}{tail_val}"
                card_triples_set.add((h, rel, t))

    triples.extend(list(card_triples_set))

    print(f"Generated {len(triples)} triples")
    return triples


def create_triples_factory(triples: list[tuple[str, str, str]]) -> TriplesFactory:
    """Convert string triples to a PyKEEN TriplesFactory.

    Args:
        triples: List of (head, relation, tail) string tuples.

    Returns:
        PyKEEN TriplesFactory ready for training.
    """
    triples_array = np.array(triples, dtype=str)
    tf = TriplesFactory.from_labeled_triples(triples_array)

    print(f"\nKG Statistics:")
    print(f"  Entities:  {tf.num_entities}")
    print(f"  Relations: {tf.num_relations}")
    print(f"  Triples:   {tf.num_triples}")

    return tf


def split_data(
    triples_factory: TriplesFactory,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> tuple[TriplesFactory, TriplesFactory, TriplesFactory]:
    """Split triples into train/validation/test sets.

    Args:
        triples_factory: The full TriplesFactory.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation (rest goes to test).

    Returns:
        Tuple of (training, validation, testing) TriplesFactories.
    """
    test_ratio = 1.0 - train_ratio - val_ratio
    training, testing = triples_factory.split(
        [train_ratio + val_ratio, test_ratio],
        random_state=42,
    )
    # Further split training into train + validation
    rel_val = val_ratio / (train_ratio + val_ratio)
    training, validation = training.split(
        [1.0 - rel_val, rel_val],
        random_state=42,
    )

    print(f"\nSplit sizes:")
    print(f"  Training:   {training.num_triples}")
    print(f"  Validation: {validation.num_triples}")
    print(f"  Testing:    {testing.num_triples}")

    return training, validation, testing


def get_fraud_labels(df: pd.DataFrame) -> dict[str, int]:
    """Extract fraud labels for transaction entities.

    Args:
        df: Merged DataFrame with isFraud column.

    Returns:
        Dict mapping transaction entity name to fraud label (0 or 1).
    """
    labels = {}
    for _, row in df.iterrows():
        txn_id = f"txn_{int(row['TransactionID'])}"
        labels[txn_id] = int(row["isFraud"])
    return labels
