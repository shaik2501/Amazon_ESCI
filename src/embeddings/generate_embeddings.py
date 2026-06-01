import pandas as pd
import numpy as np
import pickle
import os
import sys
from pathlib import Path
from sentence_transformers import SentenceTransformer

def get_data_path(filename, folder='raw'):
    local_path = Path('data') / folder / filename
    if local_path.exists():
        return str(local_path)

    colab_path = Path('/content/data') / folder / filename
    if colab_path.exists():
        return str(colab_path)

    return str(local_path)

def generate_embeddings():
    print("=" * 60)
    print("STEP 3 — Generate Product Embeddings")
    print("=" * 60)

    emb_path = get_data_path('product_embeddings.npy', 'embeddings')
    map_path = get_data_path('product_mapping.pkl', 'embeddings')

    # Ensure directory exists
    os.makedirs(os.path.dirname(emb_path), exist_ok=True)

    if os.path.exists(emb_path) and os.path.exists(map_path):
        print(f"\n✓ Embeddings already exist:")
        print(f"  - {emb_path}")
        print(f"  - {map_path}")
        print("\nDelete files to regenerate.")
        return

    try:
        products_path = get_data_path('shopping_queries_dataset_products.parquet', 'raw')

        print(f"\n📂 Loading products...")
        products = pd.read_parquet(products_path)
        print(f"   Total: {len(products)} products")

        print("🌍 Filtering for English locale (product_locale == 'us')...")
        products = products[products['product_locale'] == 'us'].copy()
        print(f"   Filtered: {len(products)} products")

        print("🧹 Dropping rows with missing titles...")
        products = products.dropna(subset=['product_title'])
        print(f"   Final: {len(products)} products")

        print("\n📝 Creating text field (title + brand)...")
        products['text'] = (
            products['product_title'].fillna('') + ' ' +
            products['product_brand'].fillna('')
        ).str.strip()

        print("\n🤖 Loading Sentence Transformer (all-MiniLM-L6-v2)...")
        print("   (First download may take a few minutes)")
        model = SentenceTransformer('all-MiniLM-L6-v2')

        print(f"\n⏳ Generating embeddings for {len(products)} products...")
        print("   This takes 15-20 minutes on CPU, 2-3 minutes on GPU")
        print("   Batch size: 64 | Show progress: yes\n")

        embeddings = model.encode(
            products['text'].tolist(),
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        print(f"\n💾 Saving embeddings to {emb_path}...")
        os.makedirs(os.path.dirname(emb_path), exist_ok=True)
        np.save(emb_path, embeddings)
        print(f"   Shape: {embeddings.shape}")
        print(f"   Size: {embeddings.nbytes / (1024**3):.2f} GB")

        print(f"\n💾 Saving product mapping to {map_path}...")
        mapping = products[['product_id', 'product_title']].reset_index(drop=True)
        with open(map_path, 'wb') as f:
            pickle.dump(mapping, f)
        print(f"   Mapping entries: {len(mapping)}")

        print("\n" + "=" * 60)
        print("✓ Embeddings generated successfully!")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error generating embeddings: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    generate_embeddings()
