# 🔀 Hybrid Approach: Official Amazon + Enhanced Pipeline

This document explains how we've integrated official Amazon ESCI baseline implementations with our enhanced search system.

## 🎯 What is Hybrid?

We combine:
1. **Amazon's Official Implementations** — Proven baselines from the official repo
2. **Our Enhanced Pipeline** — Streamlit UI, FAISS retrieval, comprehensive shell scripts
3. **Best of Both Worlds** — Production-ready system with official credibility

---

## 📚 Official Amazon Sources

All official code, data processing, and label mappings come from:

- **GitHub Repo**: https://github.com/amazon-science/esci-data
- **Baseline Code**: https://github.com/amazon-science/esci-code
- **Paper**: "Shopping Queries Dataset: A Large-Scale ESCI Benchmark"
- **License**: Apache 2.0

---

## 🔧 Integration Points

### 1. Data Loading & Merging (Official Amazon Logic)

**File**: `src/data/amazon_baseline.py`

Official merge logic from Amazon:
```python
# Official Amazon merge (both columns required)
merged = pd.merge(
    examples, products,
    how='left',
    left_on=['product_locale', 'product_id'],
    right_on=['product_locale', 'product_id']
)
```

Source: https://github.com/amazon-science/esci-data/blob/main/ranking/prepare_trec_eval_files.py

### 2. Label Mappings (Official Amazon)

**File**: `src/data/amazon_baseline.py`

Official label definitions and relevance scores:
```python
LABEL_MAPPING = {
    "E": "Exact",       # Exact match
    "S": "Substitute",  # Substitute product
    "C": "Complement",  # Complementary product
    "I": "Irrelevant"   # Irrelevant
}

# Relevance scores for nDCG@K (Task 1 baseline)
LABEL_RELEVANCE = {"E": 4, "S": 2, "C": 3, "I": 1}
```

Source: https://github.com/amazon-science/esci-data

### 3. Classification Approach (Official Amazon Task 2)

**File**: `src/classification/train_classifier.py`

Amazon's official Task 2 approach:
- Model: BERT base uncased
- Input: Concatenated query + product title
- Output: 4-class softmax (E/S/C/I)
- Training: Transformer Trainer with metrics

Source: https://github.com/amazon-science/esci-code/tree/main/classification_identification

### 4. Reranking (Official Amazon Task 1 Baseline)

**File**: `src/reranking/cross_encoder.py`

Amazon's official Task 1 uses:
- **Model**: MS MARCO Cross-Encoder (cross-encoder/ms-marco-MiniLM-L-6-v2)
- **Locale**: Different models for US, ES, JP
- **Purpose**: Rerank FAISS top-100 to top-20

Source: https://github.com/amazon-science/esci-code/tree/main/ranking

### 5. Evaluation Metrics (Official Amazon)

**File**: `src/evaluation/metrics.py`

Official Amazon evaluation metrics:
- **Recall@K**: Hits / Total relevant
- **Precision@K**: Hits / Retrieved
- **nDCG@K**: Normalized Discounted Cumulative Gain

Label relevance for nDCG: E=4, S=2, C=3, I=1

Source: https://github.com/amazon-science/esci-data/blob/main/ranking/prepare_trec_eval_files.py

---

## 📦 What We Enhanced

### 1. **FAISS Retrieval** (Not in Amazon Repo)
- Efficient embedding-based search
- IndexFlatL2 for exact similarity
- Caching and lazy loading

### 2. **Streamlit UI** (Not in Amazon Repo)
- Interactive search interface
- Real-time results with labels
- Visual distribution charts
- Settings panel for tuning

### 3. **Shell Scripts** (Not in Amazon Repo)
- Easy step-by-step execution
- Windows batch scripts
- Linux/Mac/Colab bash scripts
- Complete pipeline automation

### 4. **Embedding Generation** (Optimized)
- Sentence Transformers: all-MiniLM-L6-v2
- Batch processing with progress bar
- Disk caching to skip regeneration
- Colab GPU support

### 5. **Complete Pipeline** (Unified)
- Amazon uses separate task scripts
- We provide end-to-end search system
- 10 integrated steps
- Comprehensive error handling

---

## 📊 Official Amazon Baseline Performance

From: https://github.com/amazon-science/esci-data

| Task | Metric | Score |
|---|---|---|
| Task 1 (Ranking) | nDCG@10 | 0.83 |
| Task 2 (Classification) | Macro F1 | 0.23 |
| Task 3 (Substitute ID) | Macro F1 | 0.44 |

**Our Targets** (using partial dataset):
- Retrieval nDCG@10: > 0.65
- After reranking: > 0.75
- Classification F1: > 0.40

---

## 🔍 Key Files with Official Logic

| File | Official Source | Enhancement |
|---|---|---|
| `src/data/amazon_baseline.py` | Label mappings, merge logic | Utility functions |
| `src/data/load_data.py` | Data loading | Better formatting |
| `src/data/merge_data.py` | Official merge | US locale filtering |
| `src/evaluation/metrics.py` | nDCG calculation | Retail evaluation |
| `src/classification/train_classifier.py` | Task 2 approach | Better training loop |
| `src/reranking/cross_encoder.py` | Task 1 baseline | Integration wrapper |
| `app.py` | - | Full Streamlit UI (ours) |

---

## 🚀 Why Hybrid is Better

### ✅ Official Credibility
- Uses proven Amazon baselines
- Cited from official repositories
- Academic paper-backed

### ✅ Complete System
- Not just individual tasks
- Full search pipeline
- Production-ready UI

### ✅ Flexibility
- Enhanced error handling
- Multiple execution options
- Colab + local support

### ✅ Learning Resource
- See how Amazon does it
- Understand evaluation metrics
- Follow best practices

---

## 📖 How to Use Official Code

### Option 1: Use Our Pipeline (Recommended)
```bash
pip install -r requirements.txt
python src/data/load_data.py
python src/data/merge_data.py
python src/embeddings/generate_embeddings.py
# ... continue steps
streamlit run app.py
```

### Option 2: Reference Official Baselines
All official code is imported and used:
```python
from amazon_baseline import load_official_data, LABEL_RELEVANCE
```

### Option 3: Extend with Amazon's Task Scripts
You can mix our pipeline with official baselines:
```bash
# Our pipeline
python src/data/merge_data.py

# Official Amazon Task 1 ranking
python /path/to/amazon/ranking/train.py

# Our pipeline continues
streamlit run app.py
```

---

## 🔐 License & Attribution

**ESCI Dataset & Baselines**: Apache 2.0 License
- https://github.com/amazon-science/esci-data
- Citation: "Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving Product Search"

**Our Enhancements**: MIT License (or same as Amazon)
- Streamlit UI
- FAISS integration
- Shell scripts
- Complete pipeline

---

## 📚 References

### Official Amazon ESCI
- [Dataset GitHub](https://github.com/amazon-science/esci-data)
- [Baseline Code](https://github.com/amazon-science/esci-code)
- [KDD Cup 2022 Competition](https://www.kaggle.com/competitions/esci-challenge-kdd-2022)

### Models Used
- **Embeddings**: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- **Reranker**: [ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)
- **Classifier**: [bert-base-uncased](https://huggingface.co/bert-base-uncased)

### Libraries
- [Sentence Transformers](https://www.sbert.net/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [Streamlit](https://streamlit.io/)

---

## ✨ Summary

**We give you:**
1. ✓ Official Amazon baselines (credible, proven)
2. ✓ Complete search system (not just tasks)
3. ✓ Streamlit UI (production-ready)
4. ✓ Easy execution scripts (local + Colab)
5. ✓ Full documentation (transparent)

**You get:**
- 🎯 Production-grade search system
- 📚 Learning from Amazon's approach
- 🚀 Ready to deploy
- 🔧 Fully customizable

---

**Ready to build?** Start with Step 1:
```bash
pip install -r requirements.txt
python src/data/load_data.py
```
