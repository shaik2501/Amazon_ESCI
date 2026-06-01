# ⚡ Quick Start Guide

## 🏃 Fastest Way to Get Running (5 minutes)

### Windows
```bash
# 1. Install Python packages
pip install -r requirements.txt

# 2. Run everything automatically
run_all_steps.sh

# 3. Launch UI
streamlit run app.py
```

### Mac/Linux/Colab
```bash
# 1. Install Python packages
pip install -r requirements.txt

# 2. Run everything automatically
bash run_all_steps.sh

# 3. Launch UI
streamlit run app.py
```

---

## 🚀 One at a Time (Recommended)

### Windows Batch Scripts
```bash
run_step1.bat    # ✓ 1 min   — Load & inspect data
run_step2.bat    # ✓ 2 mins  — Merge dataset
run_step3.bat    # ✓ 15-20 mins — Generate embeddings
run_step4.bat    # ✓ 2-3 mins — Build FAISS
run_step5.bat    # ✓ 1 min   — Test retrieval
run_step6.bat    # ✓ 2 mins  — Evaluate metrics
run_step7.bat    # ✓ 3 mins  — Test reranking
run_step8.bat    # ✓ 1-2 hours — Train classifier ☕
run_step9.bat    # ✓ 1 min   — Test classifier
run_app.bat      # ✓ Launch — Streamlit UI
```

### Python (All Platforms)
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

---

## 📱 Google Colab (Free GPU)

1. Open Colab: https://colab.research.google.com
2. Copy this into a cell and run:

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/ESCI_Project
!pip install -r requirements.txt --quiet
!bash run_all_steps.sh
```

3. Launch UI:
```bash
!streamlit run app.py
```

**Why Colab?** 
- Embeddings: 8 mins (vs 15-20 local)
- Training: 15 mins (vs 1-2 hours local)
- **Free GPU access** ⚡

See `COLAB_SETUP.md` for detailed instructions.

---

## ✓ Quick Checklist

- ✓ Dataset files in `data/raw/` (1.03 GB downloaded)
- ✓ All folders created
- ✓ `requirements.txt` ready
- ✓ Python scripts ready (10 steps)
- ✓ Shell scripts ready (batch + bash)
- ✓ Streamlit app ready

**Next:** `pip install -r requirements.txt` → `python src/data/load_data.py`

---

## ⏱️ Time Estimates

| Step | Time | Command |
|---|---|---|
| 1 | 1 min | `python src/data/load_data.py` |
| 2 | 2 mins | `python src/data/merge_data.py` |
| 3 | 15-20 mins* | `python src/embeddings/generate_embeddings.py` |
| 4 | 2-3 mins | `python src/retrieval/build_faiss.py` |
| 5 | 1 min | `python src/retrieval/retrieve.py` |
| 6 | 2 mins | `python src/evaluation/metrics.py` |
| 7 | 3 mins | `python src/reranking/cross_encoder.py` |
| 8 | 1-2 hrs** | `python src/classification/train_classifier.py` |
| 9 | 1 min | `python src/classification/predict.py` |
| **TOTAL** | **~2.5 hours** | `bash run_all_steps.sh` |

**\* 8 mins on Colab GPU**
**\*\* 15-20 mins on Colab GPU**

---

## 🎯 What Each Step Does

```
Step 1  ▶ Load raw parquet files
         ▼
Step 2  ▶ Merge examples + products on (product_id, locale)
         ▼
Step 3  ▶ Generate 384-dim embeddings for 480K products (15 mins!)
         ▼
Step 4  ▶ Build FAISS IndexFlatL2 for fast search
         ▼
Step 5  ▶ Test: "gaming mouse" → Top 10 products
         ▼
Step 6  ▶ Evaluate: Recall@10, Precision@10, nDCG@10
         ▼
Step 7  ▶ Test reranking: FAISS → Cross-Encoder (more accurate)
         ▼
Step 8  ▶ Train BERT on 50K examples to classify E/S/C/I (1-2 hours!)
         ▼
Step 9  ▶ Test: "gaming mouse" + "Logitech G502" → E (Exact)
         ▼
Step 10 ▶ Launch interactive Streamlit UI
```

---

## 🔍 Test Your Work

After each step, check:

| Step | Expected Output |
|---|---|
| 1 | Shapes: (2.6M, 9) examples, (1M, 7) products |
| 2 | `merged_dataset.parquet` created |
| 3 | `product_embeddings.npy` (1.9 GB) |
| 4 | `faiss_index.bin` (500 MB) |
| 5 | Top 10 gaming products for "gaming mouse" |
| 6 | Recall > 0.3, nDCG > 0.5 |
| 7 | Reranked products better ranked |
| 8 | `models/esci_classifier/` exists, F1 > 0.4 |
| 9 | Correct labels (Logitech → E, Speaker → I) |
| 10 | Streamlit opens in browser |

---

## 🆘 Common Issues

**"Out of memory"**
→ Reduce batch size in `generate_embeddings.py` (64 → 32)

**"Can't find dataset files"**
→ Ensure `data/raw/*.parquet` exist

**"FAISS returns random results"**
→ Check float32 dtype in embeddings

**"Streamlit can't import"**
→ Run from project root: `cd E:\ESCI_Project`

**"Training too slow"**
→ Use Colab GPU (15 mins vs 1-2 hours)

See `README.md` for full troubleshooting.

---

## 📚 Documentation

- **Full Details**: `README.md`
- **Colab Guide**: `COLAB_SETUP.md`
- **Project Spec**: `ESCI_PROJECT_PROMPT.md`

---

## 🎬 Ready?

```bash
pip install -r requirements.txt
python src/data/load_data.py
```

Let's go! 🚀
