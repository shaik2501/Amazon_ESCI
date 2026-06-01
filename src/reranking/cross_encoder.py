from sentence_transformers import CrossEncoder
import sys
from pathlib import Path

# Add path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'retrieval'))

from retrieve import search

_model = None

def _init():
    global _model
    if _model is not None:
        return

    print("🤖 Loading Cross-Encoder (ms-marco-MiniLM-L-6-v2)...")
    print("   (First download may take a few minutes)\n")
    _model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def rerank(query, products_df, top_k=20):
    """Rerank products using cross-encoder"""
    _init()

    print(f"⏳ Computing relevance scores for {len(products_df)} candidates...")
    pairs = [[query, title] for title in products_df['product_title']]
    scores = _model.predict(pairs)

    products_df = products_df.copy()
    products_df['rerank_score'] = scores
    products_df = products_df.sort_values('rerank_score', ascending=False)
    return products_df.head(top_k).reset_index(drop=True)

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 7 — Test Reranking")
    print("=" * 60 + "\n")

    query = "gaming mouse"
    print(f"Query: '{query}'\n")

    print("=" * 60)
    print("STAGE 1 — FAISS Retrieval (Top 100)")
    print("=" * 60)
    candidates = search(query, top_k=100)
    print(f"\nTop 10 by FAISS score:")
    print(candidates[['product_title', 'faiss_score']].head(10))

    print("\n" + "=" * 60)
    print("STAGE 2 — Cross-Encoder Reranking (Top 10)")
    print("=" * 60 + "\n")
    reranked = rerank(query, candidates, top_k=10)
    print(f"\nTop 10 by Cross-Encoder score:")
    print(reranked[['product_title', 'rerank_score']])

    print("\n" + "=" * 60)
    print("✓ Reranking test completed!")
    print("=" * 60)
