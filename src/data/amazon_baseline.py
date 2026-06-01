"""
Amazon ESCI Baseline - Official Data Processing
Source: https://github.com/amazon-science/esci-data

This module implements the official Amazon data loading and processing
for the ESCI dataset, with enhanced implementations for our search system.
"""

import pandas as pd
import os

# Official Amazon ESCI Label Mappings
# From: https://github.com/amazon-science/esci-data
LABEL_MAPPING = {
    "E": "Exact",       # Exact match for the query
    "S": "Substitute",  # Can be substituted for the product in query
    "C": "Complement",  # Complements the product in the query
    "I": "Irrelevant"   # Irrelevant to the query
}

# Relevance scores for nDCG@K evaluation
LABEL_RELEVANCE = {"E": 4, "S": 2, "C": 3, "I": 1}

# Classification task mapping
LABEL_TO_ID = {"E": 0, "S": 1, "C": 2, "I": 3}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}


def load_official_data(examples_path, products_path, locale='us'):
    """
    Load official Amazon ESCI dataset files.

    Official merge logic from:
    https://github.com/amazon-science/esci-data/blob/main/ranking/prepare_trec_eval_files.py

    Args:
        examples_path: Path to shopping_queries_dataset_examples.parquet
        products_path: Path to shopping_queries_dataset_products.parquet
        locale: Filter by locale ('us', 'es', 'jp')

    Returns:
        tuple: (examples_df, products_df, merged_df)
    """

    print("📂 Loading official Amazon ESCI dataset...")

    # Load examples
    examples = pd.read_parquet(examples_path)
    print(f"   Examples: {len(examples)} rows")
    print(f"   Columns: {examples.columns.tolist()}")

    # Load products
    products = pd.read_parquet(products_path)
    print(f"   Products: {len(products)} rows")
    print(f"   Columns: {products.columns.tolist()}")

    # Filter by locale
    if locale:
        examples = examples[examples['product_locale'] == locale]
        products = products[products['product_locale'] == locale]
        print(f"\n🌍 Filtered to locale '{locale}'")
        print(f"   Examples: {len(examples)} rows")
        print(f"   Products: {len(products)} rows")

    # Official merge: both product_locale AND product_id required
    # Source: https://github.com/amazon-science/esci-data
    merged = pd.merge(
        examples,
        products,
        how='left',
        left_on=['product_locale', 'product_id'],
        right_on=['product_locale', 'product_id']
    )

    print(f"\n🔗 Merged on (product_locale, product_id)")
    print(f"   Result: {len(merged)} rows")

    return examples, products, merged


def get_task_subset(merged_df, task='all', split='train'):
    """
    Get dataset subset for official Amazon tasks.

    Tasks:
    - 'small' (Task 1): small_version == 1 (ranking, 1.1M pairs)
    - 'large' (Task 2): large_version == 1 (classification, 2.6M pairs)
    - 'all': Both versions

    Source: https://github.com/amazon-science/esci-data/blob/main/README.md

    Args:
        merged_df: Merged dataset
        task: 'small', 'large', or 'all'
        split: 'train', 'test', or None for both

    Returns:
        DataFrame: Filtered subset
    """

    subset = merged_df.copy()

    if task == 'small':
        subset = subset[subset['small_version'] == 1]
    elif task == 'large':
        subset = subset[subset['large_version'] == 1]
    # 'all' keeps both

    if split:
        subset = subset[subset['split'] == split]

    return subset.dropna(subset=['query', 'product_title', 'esci_label'])


def get_label_name(label_code):
    """Get human-readable name for label code."""
    return LABEL_MAPPING.get(label_code, "Unknown")


def get_label_relevance(label_code):
    """Get nDCG relevance score for label code."""
    return LABEL_RELEVANCE.get(label_code, 0)


def get_label_id(label_code):
    """Get classification task ID for label code."""
    return LABEL_TO_ID.get(label_code, -1)


if __name__ == "__main__":
    print("Amazon ESCI Baseline Utilities")
    print("=" * 60)
    print(f"\nLabel Mapping:")
    for code, name in LABEL_MAPPING.items():
        rel = LABEL_RELEVANCE[code]
        task_id = LABEL_TO_ID[code]
        print(f"  {code}: {name:<15} | Relevance: {rel} | Task ID: {task_id}")
