import numpy as np
import faiss
import os
import sys
from pathlib import Path

def get_model_path(filename):
    local_path = Path('models') / filename
    if local_path.exists() or 'models' not in str(local_path):
        return str(local_path)

    colab_path = Path('/content/models') / filename
    return str(colab_path)

def get_data_path(filename, folder='embeddings'):
    local_path = Path('data') / folder / filename
    if local_path.exists():
        return str(local_path)

    colab_path = Path('/content/data') / folder / filename
    if colab_path.exists():
        return str(colab_path)

    return str(local_path)

def build_index():
    print("=" * 60)
    print("STEP 4 — Build FAISS Index")
    print("=" * 60)

    index_path = get_model_path('faiss_index.bin')

    if os.path.exists(index_path):
        print(f"\n✓ {index_path} already exists.")
        print("  Skipping index build. Delete file to regenerate.")
        return

    try:
        emb_path = get_data_path('product_embeddings.npy', 'embeddings')

        print(f"\n📂 Loading embeddings from {emb_path}...")
        embeddings = np.load(emb_path)
        print(f"   Shape: {embeddings.shape}")
        print(f"   Dtype: {embeddings.dtype}")

        print("\n🔄 Converting to float32...")
        embeddings = embeddings.astype('float32')

        dimension = embeddings.shape[1]
        num_vectors = embeddings.shape[0]

        print(f"\n🏗️  Building FAISS IndexFlatL2...")
        print(f"   Dimension: {dimension}")
        print(f"   Vectors: {num_vectors:,}")

        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings)

        print(f"\n💾 Saving to {index_path}...")
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        faiss.write_index(index, index_path)

        file_size = os.path.getsize(index_path) / (1024**3)
        print(f"   File size: {file_size:.2f} GB")

        print("\n" + "=" * 60)
        print(f"✓ FAISS index built with {index.ntotal:,} vectors")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error building FAISS index: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    build_index()
