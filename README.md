# ESCI Product Search System

Amazon-style product search using the Amazon ESCI dataset with FAISS retrieval, Cross-Encoder reranking, and ESCI relevance classification.

## 🏗️ Architecture

```
User Query
    ↓
📍 FAISS Retrieval (Top 100) → Embedding-based fast search
    ↓
♻️  Cross-Encoder Reranking (Top 20) → Semantic relevance scoring
    ↓
🤖 BERT Classifier → E/S/C/I labeling
    ↓
🎨 Streamlit UI → Interactive results
```

## 📊 ESCI Labels

| Label | Meaning | Example (query: "gaming mouse") |
|---|---|---|
| **E** | Exact | Logitech G502 Gaming Mouse |
| **S** | Substitute | Razer DeathAdder (similar product) |
| **C** | Complement | Mouse Pad XL (used alongside) |
| **I** | Irrelevant | Bluetooth Speaker |

## ⚙️ Setup

### Requirements
- Python 3.8+
- ~2GB disk space (for embeddings)
- ~500MB RAM (for inference)

### Installation

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Dataset already in data/raw/
# (If not, download from https://github.com/amazon-science/esci-data)
```

## 🚀 Quick Start

### Run All Steps (Local)
```bash
# Windows
run_all_steps.bat

# Linux/Mac/Colab
bash run_all_steps.sh
```

### Or Run Step-by-Step (Windows)
```bash
run_step1.bat    # Load and inspect data
run_step2.bat    # Merge dataset
run_step3.bat    # Generate embeddings (15-20 mins)
run_step4.bat    # Build FAISS index (2-3 mins)
run_step5.bat    # Test retrieval
run_step6.bat    # Evaluate metrics
run_step7.bat    # Test reranking
run_step8.bat    # Train classifier (1-2 hours)
run_step9.bat    # Test classifier
run_app.bat      # Launch Streamlit UI
```

### Or Run Step-by-Step (Linux/Mac/Colab)
```bash
python src/data/load_data.py
python src/data/merge_data.py
python src/embeddings/generate_embeddings.py
python src/retrieval/build_faiss.py
python src/retrieval/retrieve.py
python src/evaluation/metrics.py
python src/reranking/cross_encoder.py
python src/classification/train_classifier.py
python src/classification/predict.py
streamlit run app.py
```

## 📱 Run on Google Colab

1. Upload this folder to Google Drive
2. Mount Drive in Colab:
```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/ESCI_Project
```

3. Install dependencies:
```bash
!pip install -r requirements.txt
```

4. Run steps:
```bash
!bash run_all_steps.sh
```

5. Launch Streamlit (Colab):
```bash
!streamlit run app.py &
```

## 📁 Project Structure

```
ESCI-Search-System/
├── data/
│   ├── raw/                    # Dataset files
│   ├── processed/              # Merged dataset
│   └── embeddings/             # Product vectors
├── src/
│   ├── data/                   # Data loading & merging
│   ├── embeddings/             # Embedding generation
│   ├── retrieval/              # FAISS indexing & search
│   ├── reranking/              # Cross-Encoder reranking
│   ├── classification/         # BERT classifier
│   └── evaluation/             # Metrics (Recall, Precision, nDCG)
├── models/                     # Saved FAISS index & classifier
├── app.py                      # Streamlit UI
├── requirements.txt
├── .gitignore
├── README.md
└── run_*.bat / run_*.sh        # Shell scripts
```

## 🛠️ Technology Stack

| Component | Tool | Version |
|---|---|---|
| Data | pandas, pyarrow | ≥2.0.0 |
| Embeddings | sentence-transformers | ≥2.7.0 |
| Retrieval | faiss-cpu | ≥1.7.4 |
| Reranking | sentence-transformers (CrossEncoder) | ≥2.7.0 |
| Classification | transformers (BERT) | ≥4.40.0 |
| Evaluation | scikit-learn | ≥1.3.0 |
| UI | streamlit | ≥1.30.0 |
| ML Framework | torch | ≥2.0.0 |

## 📊 Expected Performance

### Retrieval Metrics (FAISS only)
- Recall@10: > 0.50
- Precision@10: > 0.40
- nDCG@10: > 0.65

### After Reranking
- nDCG@10: > 0.75

### Classifier
- Macro F1: > 0.40
- Micro F1: > 0.65

## 🧪 Testing Checkpoints

| Step | Output | Check |
|---|---|---|
| 1 | Both parquets load | Shapes print (2.6M, 9) and (1M, 7) |
| 2 | merged_dataset.parquet | File exists with query, product_title, esci_label |
| 3 | product_embeddings.npy | Shape (480K, 384) |
| 4 | faiss_index.bin | File size ~500MB |
| 5 | FAISS search results | Top 10 include actual gaming products |
| 6 | Evaluation metrics | Recall@10 > 0.3, nDCG@10 > 0.5 |
| 7 | Reranked results | Better sorted than raw FAISS |
| 8 | esci_classifier/ | config.json exists, eval F1 > 0.4 |
| 9 | Predictions | Gaming mouse + Logitech G502 → E |
| 10 | Streamlit UI | Opens, accepts queries, shows results |

## 🐛 Troubleshooting

**Out of Memory during Step 3?**
→ Reduce `batch_size` in `generate_embeddings.py` from 64 to 32 or 16

**FAISS results look random?**
→ Check embeddings dtype is float32

**Cross-Encoder is slow?**
→ Normal. It processes pairs sequentially. Reduce `top_rerank` in UI.

**Classifier biased toward "I"?**
→ Dataset is imbalanced. This is expected; it's a realistic distribution.

**Can't import modules in Streamlit?**
→ Run from project root. Verify `sys.path.append()` lines in app.py

## 📚 References

- **Amazon ESCI Dataset**: https://github.com/amazon-science/esci-data
- **Sentence Transformers**: https://www.sbert.net/
- **FAISS**: https://github.com/facebookresearch/faiss
- **Hugging Face Transformers**: https://huggingface.co/

## 📄 License

This project uses publicly available datasets and models. Refer to each dependency's license.

---

**Built with ❤️ for Amazon ESCI Challenge**
