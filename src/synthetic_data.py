"""
Generate a synthetic financial Knowledge Graph with known fraud patterns.

This module creates a self-contained KG for testing the full pipeline
without requiring external dataset downloads.

Fraud patterns included:
  1. Shell company: Circular transaction chain (A→B→C→D→A)
  2. Smurfing: Many small transactions converging to one account
  3. Layering: Long chain of intermediaries between source and destination
"""

import random
from dataclasses import dataclass, field

random.seed(42)


@dataclass
class SyntheticKGResult:
    """Container for the generated synthetic KG."""
    triples: list[tuple[str, str, str]]
    fraud_labels: dict[str, int]  # transaction entity → 0 or 1
    fraud_triples: list[tuple[str, str, str]]  # triples involved in fraud
    pattern_info: dict[str, list[tuple[str, str, str]]]  # pattern_name → triples


def generate_synthetic_kg(
    n_accounts: int = 100,
    n_merchants: int = 20,
    n_persons: int = 50,
    n_normal_transactions: int = 500,
) -> SyntheticKGResult:
    """Generate a synthetic financial KG with fraud patterns.

    Args:
        n_accounts: Number of legitimate account entities.
        n_merchants: Number of merchant entities.
        n_persons: Number of person entities.
        n_normal_transactions: Number of normal (non-fraud) transactions.

    Returns:
        SyntheticKGResult with triples, labels, and pattern metadata.
    """
    triples = []
    fraud_labels = {}
    pattern_info = {}

    accounts = [f"account_{i}" for i in range(n_accounts)]
    merchants = [f"merchant_{i}" for i in range(n_merchants)]
    persons = [f"person_{i}" for i in range(n_persons)]

    # --- Person-Account ownership ---
    # Each person controls 1-3 accounts
    available_accounts = list(accounts)
    random.shuffle(available_accounts)
    idx = 0
    for person in persons:
        n_owned = random.randint(1, min(3, max(1, len(available_accounts) - idx)))
        for _ in range(n_owned):
            if idx < len(available_accounts):
                triples.append((person, "controls", available_accounts[idx]))
                idx += 1

    # --- Normal transactions ---
    txn_counter = 0
    for _ in range(n_normal_transactions):
        src = random.choice(accounts)
        dst = random.choice(accounts)
        while dst == src:
            dst = random.choice(accounts)

        txn_id = f"txn_{txn_counter}"
        txn_counter += 1

        triples.append((txn_id, "sent_from", src))
        triples.append((txn_id, "sent_to", dst))
        fraud_labels[txn_id] = 0

        # Some transactions involve a merchant
        if random.random() < 0.4:
            merchant = random.choice(merchants)
            triples.append((txn_id, "at_merchant", merchant))

    # --- Fraud Pattern 1: Shell Company ---
    # Circular flow: shell_A → shell_B → shell_C → shell_D → shell_A
    shell_accounts = [f"shell_account_{i}" for i in range(4)]
    shell_company = "shell_company_0"
    shell_person = "shell_person_0"

    # The shell person controls all shell accounts
    for sa in shell_accounts:
        triples.append((shell_person, "controls", sa))

    # The shell company is linked to the shell person
    triples.append((shell_person, "works_at", shell_company))

    # Circular transactions
    shell_triples = []
    for i in range(len(shell_accounts)):
        src = shell_accounts[i]
        dst = shell_accounts[(i + 1) % len(shell_accounts)]
        txn_id = f"txn_{txn_counter}"
        txn_counter += 1

        t1 = (txn_id, "sent_from", src)
        t2 = (txn_id, "sent_to", dst)
        triples.append(t1)
        triples.append(t2)
        shell_triples.extend([t1, t2])
        fraud_labels[txn_id] = 1

    # Add a legit-looking transaction into a shell account (entry point)
    legit_src = random.choice(accounts)
    txn_id = f"txn_{txn_counter}"
    txn_counter += 1
    t1 = (txn_id, "sent_from", legit_src)
    t2 = (txn_id, "sent_to", shell_accounts[0])
    triples.extend([t1, t2])
    shell_triples.extend([t1, t2])
    fraud_labels[txn_id] = 1

    pattern_info["shell_company"] = shell_triples

    # --- Fraud Pattern 2: Smurfing ---
    # Many small transactions from different accounts to one collector
    collector_account = "smurf_collector_0"
    smurf_sources = random.sample(accounts, min(10, len(accounts)))
    smurf_triples = []

    for src in smurf_sources:
        txn_id = f"txn_{txn_counter}"
        txn_counter += 1

        t1 = (txn_id, "sent_from", src)
        t2 = (txn_id, "sent_to", collector_account)
        triples.extend([t1, t2])
        smurf_triples.extend([t1, t2])
        fraud_labels[txn_id] = 1

    # Collector sends to final destination
    final_dest = "smurf_destination_0"
    txn_id = f"txn_{txn_counter}"
    txn_counter += 1
    t1 = (txn_id, "sent_from", collector_account)
    t2 = (txn_id, "sent_to", final_dest)
    triples.extend([t1, t2])
    smurf_triples.extend([t1, t2])
    fraud_labels[txn_id] = 1

    pattern_info["smurfing"] = smurf_triples

    # --- Fraud Pattern 3: Layering ---
    # Long chain: origin → L1 → L2 → L3 → L4 → L5 → destination
    layer_accounts = [f"layer_account_{i}" for i in range(5)]
    origin = random.choice(accounts)
    destination = "layer_destination_0"
    chain = [origin] + layer_accounts + [destination]
    layer_triples = []

    for i in range(len(chain) - 1):
        txn_id = f"txn_{txn_counter}"
        txn_counter += 1

        t1 = (txn_id, "sent_from", chain[i])
        t2 = (txn_id, "sent_to", chain[i + 1])
        triples.extend([t1, t2])
        layer_triples.extend([t1, t2])
        fraud_labels[txn_id] = 1

    pattern_info["layering"] = layer_triples

    # Collect all fraud triples
    fraud_triples = []
    for pattern_triples in pattern_info.values():
        fraud_triples.extend(pattern_triples)

    return SyntheticKGResult(
        triples=triples,
        fraud_labels=fraud_labels,
        fraud_triples=fraud_triples,
        pattern_info=pattern_info,
    )


def print_kg_stats(result: SyntheticKGResult) -> None:
    """Print summary statistics of the synthetic KG."""
    entities = set()
    relations = set()
    for h, r, t in result.triples:
        entities.add(h)
        entities.add(t)
        relations.add(r)

    n_fraud = sum(1 for v in result.fraud_labels.values() if v == 1)
    n_legit = sum(1 for v in result.fraud_labels.values() if v == 0)

    print(f"\n{'='*50}")
    print("Synthetic Financial KG Statistics")
    print(f"{'='*50}")
    print(f"  Total triples:      {len(result.triples)}")
    print(f"  Unique entities:    {len(entities)}")
    print(f"  Relation types:     {len(relations)} — {sorted(relations)}")
    print(f"  Transactions:       {len(result.fraud_labels)}")
    print(f"    Legitimate:       {n_legit}")
    print(f"    Fraudulent:       {n_fraud}")
    print(f"  Fraud patterns:")
    for name, pattern_triples in result.pattern_info.items():
        print(f"    {name}: {len(pattern_triples)} triples")
    print(f"{'='*50}\n")
