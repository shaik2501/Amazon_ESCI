"""
STEP 2 — Merge Examples + Products (Official Amazon ESCI Logic)
Source: https://github.com/amazon-science/esci-data
"""

import pandas as pd
import os
import sys
from pathlib import Path
from amazon_baseline import load_official_data, LABEL_MAPPING

def get_data_path(filename, folder='raw'):
    """Handle both local and Colab paths"""
    local_path = Path('data') / folder / filename
    if local_path.exists():
        return str(local_path)

    colab_path = Path('/content/data') / folder / filename
    if colab_path.exists():
        return str(colab_path)

    return str(local_path)

def merge_data():
    print("=" * 70)
    print("STEP 2 — Merge Examples + Products (Amazon Official Logic)")
    print("=" * 70)
    print("Source: https://github.com/amazon-science/esci-data\n")

    output_path = get_data_path('merged_dataset.parquet', 'processed')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if os.path.exists(output_path):
        print(f"✓ {output_path} already exists.")
        print("  Skipping merge. Delete file to regenerate.\n")
        return pd.read_parquet(output_path)

    try:
        examples_path = get_data_path('shopping_queries_dataset_examples.parquet', 'raw')
        products_path = get_data_path('shopping_queries_dataset_products.parquet', 'raw')

        # Use official Amazon merge logic
        print("Using official Amazon ESCI merge logic...")
        print("  - Merge on: (product_locale, product_id)")
        print("  - Type: left join\n")

        examples, products, merged = load_official_data(
            examples_path,
            products_path,
            locale='us'
        )

        print("\n📋 Selecting useful columns...")
        merged = merged[[
            'query', 'query_id', 'product_id',
            'product_title', 'product_brand',
            'product_description', 'esci_label',
            'small_version', 'large_version', 'split'
        ]]

        print("🧹 Dropping rows with missing titles or queries...")
        initial_len = len(merged)
        merged = merged.dropna(subset=['product_title', 'query'])
        dropped = initial_len - len(merged)
        print(f"   Dropped: {dropped:,} rows ({100*dropped/initial_len:.1f}%)")
        print(f"   Remaining: {len(merged):,} rows")

        print(f"\n📊 Label distribution after merge:")
        label_dist = merged['esci_label'].value_counts().sort_index()
        for label, count in label_dist.items():
            name = LABEL_MAPPING.get(label, "Unknown")
            pct = 100 * count / len(merged)
            print(f"   {label} ({name:<15}): {count:>10,} ({pct:>5.1f}%)")

        print(f"\n💾 Saving to {output_path}...")
        merged.to_parquet(output_path, index=False)
        file_size = os.path.getsize(output_path) / (1024**2)
        print(f"   File size: {file_size:.1f} MB")

        print("\n" + "=" * 70)
        print("Sample of merged data:")
        print("=" * 70)
        print(merged[['query', 'product_title', 'esci_label']].head(10).to_string())

        print("\n" + "=" * 70)
        print("✓ Merge completed successfully!")
        print("=" * 70)

        return merged

    except Exception as e:
        print(f"\n❌ Error during merge: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    merge_data()
