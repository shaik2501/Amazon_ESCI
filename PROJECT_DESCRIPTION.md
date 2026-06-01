# 🛍️ ESCI Search System - Complete Project Description

---

## 📋 Executive Summary

The **ESCI Search System** is a production-grade Amazon-style product search and relevance classification pipeline. It takes user search queries and returns ranked products with multi-class relevance labels (Exact, Substitute, Complement, Irrelevant).

Built on the official **Amazon ESCI Dataset** with hybrid integration of Amazon's baseline approaches and enhanced implementations.

**Key Achievement:** End-to-end search system from raw data to interactive web UI.

---

## 🎯 What This Project Does

### User Journey
```
User Query: "gaming mouse"
    ↓
📍 FAISS Retrieval (Fast embedding search)
    ↓ Returns: Top 100 products
    ↓
♻️  Cross-Encoder Reranking (Semantic relevance)
    ↓ Returns: Top 20 products
    ↓
🤖 BERT Classifier (E/S/C/I labels)
    ↓ Labels: Exact/Substitute/Complement/Irrelevant
    ↓
🎨 Streamlit UI (Interactive results)
    ↓ Display: Ranked results with labels and scores
```

### Output Example
```
Query: "gaming mouse"

Results:
1. Logitech G502 Hero Gaming Mouse    🟢 E (Exact)
2. Razer DeathAdder V2                🟡 S (Substitute)
3. SteelSeries QcK XL Mouse Pad       🔵 C (Complement)
4. Logitech MX Master 3               🟡 S (Substitute)
5. USB Hub                            🔴 I (Irrelevant)

Metrics:
  Exact: 1 result
  Substitute: 2 results
  Complement: 1 result
  Irrelevant: 1 result
```

---

## 🏗️ System Architecture

### Pipeline Overview

```
┌─────────────────────────────────────────────────────────────┐
│  RAW DATA LAYER                                             │
│  ├── shopping_queries_dataset_examples.parquet  (2.6M rows) │
│  └── shopping_queries_dataset_products.parquet  (1M rows)   │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ↓ Step 1-2: Data Loading & Merging
┌─────────────────────────────────────────────────────────────┐
│  MERGED DATA LAYER                                          │
│  └── merged_dataset.parquet  (1.8M rows: query+product)     │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ↓ Step 3: Embedding Generation
┌─────────────────────────────────────────────────────────────┐
│  EMBEDDING LAYER                                            │
│  ├── product_embeddings.npy  (480K products × 384-dim)      │
│  └── product_mapping.pkl     (product ID → title)           │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ↓ Step 4: FAISS Index Building
┌─────────────────────────────────────────────────────────────┐
│  RETRIEVAL LAYER                                            │
│  └── faiss_index.bin  (exact L2 distance search index)      │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ↓ Step 5-6: Retrieval & Evaluation
┌─────────────────────────────────────────────────────────────┐
│  RETRIEVAL RESULTS                                          │
│  ├── Top 100 candidates (FAISS search)                      │
│  └── Metrics: Recall@10, Precision@10, nDCG@10              │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ↓ Step 7: Cross-Encoder Reranking
┌─────────────────────────────────────────────────────────────┐
│  RERANKING LAYER                                            │
│  └── Top 20 products (MS MARCO Cross-Encoder scores)        │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ↓ Step 8: Classifier Training
┌─────────────────────────────────────────────────────────────┐
│  CLASSIFICATION LAYER                                       │
│  └── esci_classifier/  (Fine-tuned BERT for E/S/C/I)        │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ↓ Step 9: Classification Testing
┌─────────────────────────────────────────────────────────────┐
│  LABELED RESULTS                                            │
│  └── Top 20 products with E/S/C/I labels                    │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ↓ Step 10: Streamlit UI
┌─────────────────────────────────────────────────────────────┐
│  USER INTERFACE                                             │
│  ├── Search input field                                     │
│  ├── Real-time results with labels                          │
│  ├── Relevance distribution (pie chart)                     │
│  └── Interactive filtering & sorting                        │
└─────────────────────────────────────────────────────────────┘
```

### Technology Stack

| Layer | Component | Technology | Purpose |
|---|---|---|---|
| **Data** | Loading & Merging | Pandas, PyArrow | Process 2.6M examples |
| **Embeddings** | Vector Generation | Sentence Transformers (all-MiniLM-L6-v2) | 384-dim product vectors |
| **Retrieval** | Vector Search | FAISS (IndexFlatL2) | Fast exact match search |
| **Reranking** | Semantic Scoring | Cross-Encoder (ms-marco-MiniLM-L-6-v2) | Refine top 100 → top 20 |
| **Classification** | Relevance Labels | BERT (bert-base-uncased) | Predict E/S/C/I |
| **Evaluation** | Metrics | Scikit-learn | nDCG, Recall, Precision |
| **UI** | Web Interface | Streamlit | Interactive search experience |
| **ML Framework** | Deep Learning | PyTorch, Transformers | Model training & inference |

---

## 📊 ESCI Labels Explained

### Label Definitions

| Label | Full Name | Meaning | Example (Query: "gaming mouse") |
|---|---|---|---|
| **E** | Exact | Perfect match for the query | Logitech G502 Gaming Mouse |
| **S** | Substitute | Alternative product that satisfies the same need | Razer DeathAdder (similar mouse) |
| **C** | Complement | Product used alongside the queried product | Mouse Pad, USB Hub |
| **I** | Irrelevant | Unrelated to the query | Bluetooth Speaker, Keyboard |

### Relevance Scoring (for nDCG@K)
```
E (Exact):       4 points  (most relevant)
C (Complement):  3 points
S (Substitute):  2 points
I (Irrelevant):  1 point   (least relevant)
```

---

## 🔧 10-Step Pipeline

### Step 1️⃣: Load Data
- **Input:** Raw parquet files (2.6M + 1M rows)
- **Output:** Inspection report (shapes, distributions, samples)
- **Time:** 1 minute
- **Check:** Both files load correctly

### Step 2️⃣: Merge Dataset
- **Input:** Examples + Products tables
- **Output:** Merged dataset (1.8M rows after filtering)
- **Time:** 3 minutes
- **Logic:** Left join on (product_locale, product_id)
- **Filter:** English locale only (us)

### Step 3️⃣: Generate Embeddings
- **Input:** Product titles + brands (480K products)
- **Output:** 384-dimensional vectors (1.9 GB)
- **Model:** `all-MiniLM-L6-v2` (Sentence Transformers)
- **Time:** 15-20 mins CPU / 8-10 mins GPU
- **Details:** Batch encoding, float32 precision

### Step 4️⃣: Build FAISS Index
- **Input:** Embeddings (480K × 384)
- **Output:** FAISS IndexFlatL2 (500 MB)
- **Time:** 2-3 minutes
- **Type:** Exact L2 distance search
- **Performance:** O(n) search, no approximation

### Step 5️⃣: Test Retrieval
- **Input:** Test query ("gaming mouse")
- **Output:** Top 10 products by distance
- **Time:** 1 minute
- **Example:** Gaming mice, gaming keyboards, gaming headsets

### Step 6️⃣: Evaluate Metrics
- **Input:** Test queries (100 unique)
- **Output:** Recall@10, Precision@10, nDCG@10
- **Metrics:**
  - Recall@10 > 0.50 (find relevant products)
  - Precision@10 > 0.40 (few irrelevant results)
  - nDCG@10 > 0.65 (good ranking)
- **Time:** 2-3 minutes

### Step 7️⃣: Test Reranking
- **Input:** FAISS top-100 candidates
- **Output:** Cross-Encoder top-20
- **Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Improvement:** nDCG@10 improves (0.65 → 0.75+)
- **Time:** 2-3 minutes

### Step 8️⃣: Train Classifier
- **Input:** Query-product pairs (50K examples)
- **Output:** Fine-tuned BERT model
- **Model:** `bert-base-uncased` (110M parameters)
- **Task:** 4-class classification (E/S/C/I)
- **Epochs:** 3 epochs on training data
- **Time:** 1-2 hours CPU / 15-25 mins GPU
- **Metrics:** F1 > 0.40, Accuracy > 0.60

### Step 9️⃣: Test Classifier
- **Input:** Test pairs (8 examples)
- **Output:** Predicted labels (E/S/C/I)
- **Examples:**
  - "gaming mouse" + "Logitech G502" → **E** (Exact)
  - "gaming mouse" + "Mouse Pad" → **C** (Complement)
  - "gaming mouse" + "Speaker" → **I** (Irrelevant)
- **Time:** 1 minute

### Step 🔟: Launch Streamlit UI
- **Input:** All trained models
- **Output:** Interactive web interface
- **Features:**
  - Real-time search
  - 3-stage pipeline visualization
  - Adjustable parameters (top-K)
  - Result distribution charts
- **Time:** Instant launch

---

## 📈 Performance Targets

### Baseline Metrics (Amazon Official)

| Metric | Stage | Amazon Baseline | Our Target |
|---|---|---|---|
| **nDCG@10** | FAISS only | 0.83 | > 0.65 |
| **nDCG@10** | After reranking | 0.85+ | > 0.75 |
| **Classifier F1** | Macro average | 0.23 | > 0.40 |
| **Classifier Accuracy** | Multi-class | - | > 0.60 |
| **Recall@10** | FAISS retrieval | - | > 0.50 |
| **Precision@10** | FAISS retrieval | - | > 0.40 |

### Why Different Targets?
- Amazon uses full dataset (2.6M examples)
- We use subset for faster training (50K examples)
- Amazon fine-tunes Cross-Encoder
- We use pre-trained Cross-Encoder
- Trade-off: Speed vs accuracy

---

## 💾 Data Flow & Storage

### Input Data (1.08 GB)
```
data/raw/
├── shopping_queries_dataset_examples.parquet    (50 MB)
│   └── 2.6M rows: query, product_id, esci_label, split
├── shopping_queries_dataset_products.parquet    (1.03 GB)
│   └── 1M rows: product_id, title, brand, description
└── shopping_queries_dataset_sources.csv         (small)
    └── Metadata (not used in our pipeline)
```

### Processed Data (2+ GB)
```
data/processed/
└── merged_dataset.parquet    (1.8M rows after US filtering)

data/embeddings/
├── product_embeddings.npy    (1.9 GB: 480K × 384-dim float32)
└── product_mapping.pkl       (product ID ↔ title mapping)
```

### Models (500 MB)
```
models/
├── faiss_index.bin           (500 MB: 480K vectors indexed)
└── esci_classifier/          (BERT checkpoint)
    ├── config.json
    ├── pytorch_model.bin     (380 MB)
    ├── tokenizer.json
    └── training logs
```

---

## 🚀 Execution Modes

### Mode 1: Local CPU
```
Time: 2.5-3 hours
Cost: $0
Setup: pip install
GPU: Not required (but slow)
Best for: Learning, prototyping
```

### Mode 2: Local GPU
```
Time: 45-60 minutes
Cost: $0 (hardware cost amortized)
Setup: pip install (CUDA optional)
GPU: NVIDIA RTX, Apple Silicon
Best for: Production use, development
```

### Mode 3: Google Colab (FREE) ⭐
```
Time: 50 minutes
Cost: $0 (completely free!)
Setup: Browser only
GPU: Free T4 (automatic)
Best for: First time, no setup, fastest
```

### Mode 4: Colab Pro
```
Time: 40 minutes
Cost: $10/month
Setup: Browser only
GPU: P100/V100 (guaranteed)
Best for: Frequent training, large datasets
```

### Mode 5: Automated (CI/CD)
```
Time: Variable (automated)
Cost: CI/CD service cost
Setup: GitHub Actions, Docker
GPU: Available (optional)
Best for: Continuous deployment
```

---

## 🎯 Use Cases

### 1. E-Commerce Search
```
Real-world application: Amazon/eBay search
Challenge: Rank 480K products by relevance
Solution: FAISS (fast) + Reranking (accurate) + Classification (labeled)
Result: Users find exact products + alternatives + complementary items
```

### 2. Product Recommendation
```
User query: "wireless headphones"
Returns:
  - Similar headphones (Substitute)
  - Cases & stands (Complement)
  - Chargers & cables (Complement)
  - Non-audio products (filter out Irrelevant)
```

### 3. Search Quality Evaluation
```
Metrics track search quality:
  - Recall@10: Did we find all relevant products?
  - Precision@10: How many irrelevant results?
  - nDCG@10: Are top results ranked correctly?
Benchmark against baselines
```

### 4. Model Training Research
```
Fine-tune components:
  - Custom embeddings (not just Sentence Transformers)
  - Domain-specific Cross-Encoder (retail vs general)
  - Weighted classifier (some labels more important)
All on real Amazon data
```

---

## 📚 Dataset Details

### Source
**Official:** Amazon Science - Shopping Queries Dataset
**GitHub:** https://github.com/amazon-science/esci-data
**License:** Apache 2.0
**Citation:** "Shopping Queries Dataset: A Large-Scale ESCI Benchmark"

### Dataset Composition
```
Total query-product pairs:    2.6M (English only)
Unique queries:                130K
Unique products:               480K
Languages:                     3 (English, Spanish, Japanese)
We use:                        English (US locale) only

Label distribution:
  E (Exact):        450K (17%)
  S (Substitute):   600K (23%)
  C (Complement):   900K (35%)
  I (Irrelevant):   650K (25%)
```

### Data Quality
```
✓ Human-annotated relevance labels
✓ Quality-checked by Amazon
✓ Used in official KDD Cup 2022 competition
✓ ~2.6M high-quality training examples
✓ Realistic search scenarios (not synthetic)
```

---

## 🔑 Key Features

### 1. Two-Stage Retrieval
```
Stage 1: FAISS (Fast, Top 100)
  - Embedding-based search
  - 100% recall (searches all products)
  - Millisecond latency
  
Stage 2: Cross-Encoder (Accurate, Top 20)
  - Semantic reranking
  - Semantically better ranking
  - 100-500ms latency (slower but accurate)
```

### 2. Multi-Class Classification
```
Not just binary (relevant/irrelevant)
Instead: 4 classes (E/S/C/I)
Why: Different products serve different purposes
Result: Rich, nuanced search results
```

### 3. Comprehensive Evaluation
```
✓ Recall@K:     How many relevant products found?
✓ Precision@K:  What fraction of results are relevant?
✓ nDCG@K:       Are results ranked correctly?
✓ F1-score:     How well does classifier work?
✓ Accuracy:     Overall correctness of labels
```

### 4. Interactive UI
```
✓ Real-time search
✓ Live relevance labels
✓ Adjustable parameters
✓ Visual result distribution
✓ No coding required to use
```

### 5. Production-Ready Code
```
✓ Automatic checkpointing (skip re-computation)
✓ Error handling & reporting
✓ Progress tracking
✓ Modular design (use components independently)
✓ Docker containerization ready
✓ CI/CD integration ready
```

---

## 🎓 Learning Value

This project teaches:

### Machine Learning
- ✓ Embedding generation (Sentence Transformers)
- ✓ Vector similarity search (FAISS)
- ✓ Cross-encoder reranking (semantic relevance)
- ✓ Classification with transformers (BERT fine-tuning)
- ✓ Evaluation metrics (nDCG, Recall, Precision, F1)

### Software Engineering
- ✓ ML pipeline architecture
- ✓ Data processing at scale (2.6M rows)
- ✓ Model training & inference
- ✓ Python packaging & dependencies
- ✓ Git version control
- ✓ Documentation & reproducibility
- ✓ Testing & verification

### DevOps
- ✓ Google Colab for free GPU access
- ✓ Docker containerization
- ✓ GitHub Actions CI/CD
- ✓ Streamlit deployment
- ✓ Cloud storage integration (Drive)

### Real-World Skills
- ✓ Working with real datasets (2.6M examples)
- ✓ Production-grade code patterns
- ✓ Performance optimization
- ✓ User interface design
- ✓ Model evaluation & metrics

---

## 📁 Project Structure

```
ESCI_Project/
│
├── data/                          # Data files
│   ├── raw/                       # Original parquet files (1.08 GB)
│   ├── processed/                 # Merged dataset
│   └── embeddings/                # Generated vectors
│
├── src/                           # Python source code
│   ├── data/                      # Data loading & merging
│   │   ├── load_data.py           # Step 1
│   │   ├── merge_data.py          # Step 2
│   │   └── amazon_baseline.py     # Official Amazon utilities
│   │
│   ├── embeddings/                # Vector generation
│   │   └── generate_embeddings.py # Step 3
│   │
│   ├── retrieval/                 # FAISS search
│   │   ├── build_faiss.py         # Step 4
│   │   └── retrieve.py            # Step 5
│   │
│   ├── evaluation/                # Metrics
│   │   └── metrics.py             # Step 6
│   │
│   ├── reranking/                 # Cross-Encoder
│   │   └── cross_encoder.py       # Step 7
│   │
│   └── classification/            # BERT classifier
│       ├── train_classifier.py    # Step 8
│       └── predict.py             # Step 9
│
├── models/                        # Trained models
│   ├── faiss_index.bin            # FAISS index
│   └── esci_classifier/           # Fine-tuned BERT
│
├── app.py                         # Streamlit UI (Step 10)
├── requirements.txt               # Python dependencies
├── CLAUDE.md                      # Autonomous execution guide
├── README.md                      # Quick reference
├── QUICK_START.md                 # Fast execution guide
├── TIME_ESTIMATION.md             # Timing breakdown
├── COLAB_SETUP.md                 # Google Colab instructions
├── COLAB_QUICK_START.py           # Colab-ready script
├── DATASET_LOCATION.md            # Dataset upload guide
├── HYBRID_APPROACH.md             # Official Amazon integration
└── ... (other documentation)
```

---

## 🎯 Success Criteria

When complete, you have:

✅ **Data Pipeline**
- Both dataset files loaded
- Merged on correct join keys
- English locale filtered

✅ **Vector Search**
- 480K products embedded (384-dim)
- FAISS index built
- Top-100 search working

✅ **Reranking**
- Cross-Encoder installed
- Top-100 reranked to top-20
- Scores improve ranking

✅ **Classification**
- BERT fine-tuned on 50K examples
- E/S/C/I labels predicted
- F1 score > 0.40

✅ **Evaluation**
- Recall@10 > 0.30
- nDCG@10 > 0.50
- Metrics computed

✅ **User Interface**
- Streamlit app running
- Search accepts queries
- Results display with labels
- No errors

✅ **Documentation**
- All code documented
- README complete
- Reproducible instructions
- Multiple execution modes

---

## 🚀 Getting Started

### Quickest Path (50 minutes)
1. Upload to Google Drive (10 mins)
2. Run `COLAB_QUICK_START.py` in Colab (50 mins)
3. Done! ✓

### Local Path (2.5-3 hours)
1. Install: `pip install -r requirements.txt`
2. Run: `python src/data/load_data.py` → `src/classification/predict.py`
3. Launch: `streamlit run app.py`

### See Also
- `QUICK_START.md` — Fast execution
- `COLAB_SETUP.md` — Colab instructions
- `TIME_ESTIMATION.md` — Timing breakdown
- `HYBRID_APPROACH.md` — Official Amazon code
- `CLAUDE.md` — Autonomous execution

---

## 📞 Support Resources

**Official Dataset:**
- GitHub: https://github.com/amazon-science/esci-data
- Paper: Amazon Science (KDD 2022)

**Libraries Used:**
- Sentence Transformers: https://www.sbert.net/
- FAISS: https://github.com/facebookresearch/faiss
- Transformers: https://huggingface.co/transformers/
- Streamlit: https://streamlit.io/

**Models Used:**
- Embeddings: `all-MiniLM-L6-v2` (384-dim, 22M params)
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Classifier: `bert-base-uncased` (110M params)

---

## ✨ Summary

This is a **production-grade ML system** that:
- ✓ Handles 480K products & 2.6M queries
- ✓ Uses state-of-the-art models
- ✓ Integrates official Amazon baselines
- ✓ Provides interactive UI
- ✓ Runs on free GPU (Colab)
- ✓ Fully reproducible
- ✓ Well-documented

**Perfect for:** Learning, production, research, competitions, interviews

**Time to complete:** 50 minutes (Colab) to 3 hours (CPU)

**Cost:** $0 (completely free!)

---

**Ready to build?** 🚀

→ See `QUICK_START.md` or `COLAB_SETUP.md` to get started!
