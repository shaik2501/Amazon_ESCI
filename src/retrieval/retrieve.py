import numpy as np
import faiss
import pickle
import os
import sys
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Global cache
_model = None
_index = None
_products = None

def get_model_path(filename):
    local_path = Path('models') / filename
    if local_path.exists():
        return str(local_path)
    colab_path = Path('/content/models') / filename
    return str(colab_path)

def get_data_path(filename, folder='embeddings'):
    local_path = Path('data') / folder / filename
    if local_path.exists():
        return str(local_path)
    colab_path = Path('/content/data') / folder / filename
    return str(colab_path)

def _init():
    global _model, _index, _products

    if _model is not None:
        return

    try:
        print("=" * 60)
        print("Initializing Retrieval System...")
        print("=" * 60)

        print("\n🤖 Loading embedding model...")
        _model = SentenceTransformer('all-MiniLM-L6-v2')

        index_path = get_model_path('faiss_index.bin')
        print(f"\n📂 Loading FAISS index from {index_path}...")
        _index = faiss.read_index(index_path)

        map_path = get_data_path('product_mapping.pkl', 'embeddings')
        print(f"📂 Loading product mapping from {map_path}...")
        with open(map_path, 'rb') as f:
            _products = pickle.load(f)

        print(f"\n✓ Ready. {_index.ntotal:,} products indexed.")
        print("=" * 60 + "\n")

    except Exception as e:
        print(f"\n❌ Error initializing retrieval: {e}")
        print("\nMake sure you've completed:")
        print("  - Step 3: python src/embeddings/generate_embeddings.py")
        print("  - Step 4: python src/retrieval/build_faiss.py")
        sys.exit(1)

def search(query, top_k=100):
    _init()
    query_vec = _model.encode([query], convert_to_numpy=True).astype('float32')
    distances, indices = _index.search(query_vec, top_k)

    results = _products.iloc[indices[0]].copy()
    results['faiss_score'] = distances[0]
    return results.reset_index(drop=True)

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 5 — Test Retrieval")
    print("=" * 60 + "\n")

    query = "gaming mouse"
    print(f"Query: '{query}'")
    print("\nSearching (top 10)...\n")

    results = search(query, top_k=10)
    print(results[['product_title', 'faiss_score']])

    print("\n" + "=" * 60)
    print("✓ Retrieval test completed!")
    print("=" * 60)
