#!/bin/bash
# Complete ESCI Pipeline - Run all steps in order

set -e  # Exit on error

echo "========================================"
echo "ESCI Search System - Complete Pipeline"
echo "========================================"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

# Step 1
echo -e "\n[1/10] Loading data..."
python src/data/load_data.py

# Step 2
echo -e "\n[2/10] Merging dataset..."
python src/data/merge_data.py

# Step 3
echo -e "\n[3/10] Generating embeddings (15-20 mins)..."
python src/embeddings/generate_embeddings.py

# Step 4
echo -e "\n[4/10] Building FAISS index (2-3 mins)..."
python src/retrieval/build_faiss.py

# Step 5
echo -e "\n[5/10] Testing retrieval..."
python src/retrieval/retrieve.py

# Step 6
echo -e "\n[6/10] Evaluating retrieval..."
python src/evaluation/metrics.py

# Step 7
echo -e "\n[7/10] Testing reranking..."
python src/reranking/cross_encoder.py

# Step 8
echo -e "\n[8/10] Training classifier (1-2 hours on CPU)..."
python src/classification/train_classifier.py

# Step 9
echo -e "\n[9/10] Testing classifier..."
python src/classification/predict.py

echo -e "\n========================================"
echo "✓ All steps completed!"
echo "========================================"
echo -e "\nTo launch the UI, run:"
echo "  streamlit run app.py"
