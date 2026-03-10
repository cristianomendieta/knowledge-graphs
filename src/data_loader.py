"""
Load and merge IEEE-CIS Fraud Detection dataset.

Expected files in data_dir:
  - train_transaction.csv
  - train_identity.csv
"""

import os
import pandas as pd


def load_transactions(data_dir: str) -> pd.DataFrame:
    """Load transaction data."""
    path = os.path.join(data_dir, "train_transaction.csv")
    cols = [
        "TransactionID", "isFraud", "TransactionAMT", "TransactionDT",
        "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
        "addr1", "addr2", "P_emaildomain", "R_emaildomain",
    ]
    df = pd.read_csv(path, usecols=cols)
    print(f"Loaded transactions: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def load_identity(data_dir: str) -> pd.DataFrame:
    """Load identity/device data."""
    path = os.path.join(data_dir, "train_identity.csv")
    cols = ["TransactionID", "DeviceType", "DeviceInfo"]
    df = pd.read_csv(path, usecols=cols)
    print(f"Loaded identity: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def merge_data(transactions: pd.DataFrame, identity: pd.DataFrame) -> pd.DataFrame:
    """Left join transactions with identity on TransactionID."""
    df = transactions.merge(identity, on="TransactionID", how="left")
    print(f"Merged dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def load_dataset(data_dir: str, sample_size: int = None) -> pd.DataFrame:
    """Load, merge, and optionally subsample the IEEE-CIS dataset.

    Args:
        data_dir: Path to directory containing the CSV files.
        sample_size: If set, randomly sample this many transactions.
                     Useful for quick experiments.

    Returns:
        Merged DataFrame with transaction + identity data.
    """
    transactions = load_transactions(data_dir)
    identity = load_identity(data_dir)
    df = merge_data(transactions, identity)

    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        print(f"Subsampled to {sample_size} transactions")

    fraud_count = df["isFraud"].sum()
    fraud_pct = 100 * fraud_count / len(df)
    print(f"Fraud rate: {fraud_count}/{len(df)} ({fraud_pct:.2f}%)")

    return df
