import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'retrieval'))

from retrieve import search

# Official Amazon ESCI label relevance scores
# From: https://github.com/amazon-science/esci-data
LABEL_RELEVANCE = {"E": 4, "S": 2, "C": 3, "I": 1}

def get_data_path(filename, folder='processed'):
    local_path = Path('data') / folder / filename
    if local_path.exists():
        return str(local_path)
    colab_path = Path('/content/data') / folder / filename
    return str(colab_path)

def dcg(relevances):
    """Calculate Discounted Cumulative Gain"""
    return sum(rel / np.log2(i + 2) for i, rel in enumerate(relevances))

def ndcg_at_k(retrieved_labels, ideal_labels, k):
    """Calculate Normalized DCG@K"""
    retrieved_dcg = dcg(retrieved_labels[:k])
    ideal_dcg = dcg(sorted(ideal_labels, reverse=True)[:k])
    return retrieved_dcg / ideal_dcg if ideal_dcg > 0 else 0

def evaluate(top_k=10, num_queries=100):
    print("=" * 60)
    print("STEP 6 — Evaluate Retrieval")
    print("=" * 60)

    try:
        merged_path = get_data_path('merged_dataset.parquet', 'processed')
        print(f"\n📂 Loading merged dataset from {merged_path}...")
        merged = pd.read_parquet(merged_path)

        test = merged[merged['split'] == 'test']
        print(f"   Test set: {len(test)} rows")

        queries = test['query'].unique()[:num_queries]
        print(f"   Evaluating on {len(queries)} unique queries\n")

        recall_scores = []
        precision_scores = []
        ndcg_scores = []

        print(f"{'Query':<40} {'Recall':<10} {'Precision':<12} {'nDCG':<10}")
        print("-" * 80)

        for i, query in enumerate(queries, 1):
            query_data = test[test['query'] == query]

            # Ground truth labels per product
            truth = dict(zip(
                query_data['product_id'],
                query_data['esci_label'].map(LABEL_RELEVANCE)
            ))

            # Exact matches only
            relevant = set(
                query_data[query_data['esci_label'] == 'E']['product_id'].tolist()
            )

            if not relevant:
                continue

            # Retrieve
            results = search(query, top_k=top_k)
            retrieved_ids = results['product_id'].tolist()

            # Recall: hits / total relevant
            hit = len(relevant & set(retrieved_ids))
            recall_scores.append(hit / len(relevant))

            # Precision: hits / retrieved
            precision_scores.append(hit / top_k)

            # nDCG
            retrieved_labels = [truth.get(pid, 0) for pid in retrieved_ids]
            ideal_labels = list(truth.values())
            ndcg_scores.append(ndcg_at_k(retrieved_labels, ideal_labels, top_k))

            # Print progress
            if i % 10 == 0:
                q_short = query[:37] + '...' if len(query) > 40 else query
                print(f"{q_short:<40} {recall_scores[-1]:<10.4f} {precision_scores[-1]:<12.4f} {ndcg_scores[-1]:<10.4f}")

        print("-" * 80)
        print("\n" + "=" * 60)
        print(f"EVALUATION RESULTS ({len(recall_scores)} queries)")
        print("=" * 60)
        print(f"\nRecall@{top_k}:    {np.mean(recall_scores):.4f} ± {np.std(recall_scores):.4f}")
        print(f"Precision@{top_k}: {np.mean(precision_scores):.4f} ± {np.std(precision_scores):.4f}")
        print(f"nDCG@{top_k}:      {np.mean(ndcg_scores):.4f} ± {np.std(ndcg_scores):.4f}")

        print("\n📊 Baseline targets:")
        print(f"  Recall@10    > 0.50 ✓" if np.mean(recall_scores) > 0.50 else f"  Recall@10    > 0.50 ✗")
        print(f"  Precision@10 > 0.40 ✓" if np.mean(precision_scores) > 0.40 else f"  Precision@10 > 0.40 ✗")
        print(f"  nDCG@10      > 0.65 ✓" if np.mean(ndcg_scores) > 0.65 else f"  nDCG@10      > 0.65 ✗")

        print("\n" + "=" * 60)
        print("✓ Evaluation completed!")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    evaluate(top_k=10, num_queries=100)
