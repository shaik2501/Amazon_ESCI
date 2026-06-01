"""
STEP 1 — Load and Inspect Amazon ESCI Dataset
Source: https://github.com/amazon-science/esci-data
"""

import pandas as pd
import sys
from pathlib import Path
from amazon_baseline import load_official_data, LABEL_MAPPING

def get_data_path(filename):
    """Handle both local and Colab paths"""
    local_path = Path('data/raw') / filename
    if local_path.exists():
        return str(local_path)

    colab_path = Path('/content/data/raw') / filename
    if colab_path.exists():
        return str(colab_path)

    raise FileNotFoundError(f"Could not find {filename}")

def load_data():
    print("=" * 70)
    print("STEP 1 — Load and Inspect Amazon ESCI Dataset")
    print("=" * 70)
    print("Source: https://github.com/amazon-science/esci-data\n")

    try:
        examples_path = get_data_path('shopping_queries_dataset_examples.parquet')
        products_path = get_data_path('shopping_queries_dataset_products.parquet')

        examples, products, _ = load_official_data(examples_path, products_path, locale=None)

        print("\n" + "=" * 70)
        print("LABEL DISTRIBUTION")
        print("=" * 70)
        label_dist = examples['esci_label'].value_counts().sort_index()
        for label, count in label_dist.items():
            name = LABEL_MAPPING.get(label, "Unknown")
            pct = 100 * count / len(examples)
            print(f"  {label} ({name:<15}): {count:>10,} ({pct:>5.1f}%)")

        print("\n" + "=" * 70)
        print("LOCALE DISTRIBUTION")
        print("=" * 70)
        locale_dist = examples['product_locale'].value_counts()
        for locale, count in locale_dist.items():
            pct = 100 * count / len(examples)
            print(f"  {locale}: {count:>10,} ({pct:>5.1f}%)")

        print("\n" + "=" * 70)
        print("DATASET VERSIONS")
        print("=" * 70)
        small_count = examples['small_version'].sum()
        large_count = examples['large_version'].sum()
        print(f"  Task 1 (Ranking, small_version):      {small_count:>10,} examples")
        print(f"  Task 2 (Classification, large_version): {large_count:>10,} examples")

        print("\n" + "=" * 70)
        print("SAMPLE DATA")
        print("=" * 70)
        print("\nExamples (first 3):")
        print(examples[['query', 'product_id', 'esci_label', 'split']].head(3).to_string())

        print("\n\nProducts (first 3):")
        print(products[['product_id', 'product_title', 'product_brand']].head(3).to_string())

        print("\n" + "=" * 70)
        print("✓ Data loaded successfully!")
        print("=" * 70)

        return examples, products

    except Exception as e:
        print(f"\n❌ Error loading data: {e}")
        print("\nMake sure dataset files are in:")
        print("  - data/raw/shopping_queries_dataset_examples.parquet")
        print("  - data/raw/shopping_queries_dataset_products.parquet")
        sys.exit(1)

if __name__ == "__main__":
    load_data()
