# ESCI Search System — Complete Project Build Prompt

## ROLE

You are building a production-grade Amazon-style product search and relevance system from scratch. The user has cloned the Amazon ESCI dataset and wants a complete pipeline that retrieves, reranks, classifies, and displays products with E/S/C/I relevance labels.

Build the project end-to-end. Write every file. Test each step before moving to the next. Do not skip steps.

---

## PROJECT OVERVIEW

### What this project does

When a user searches for a product (example: "gaming mouse"), the system:

1. Embeds the query using Sentence Transformers
2. Searches a FAISS index of all products → returns Top 100 candidates
3. Reranks those 100 using a Cross-Encoder → returns Top 20
4. Classifies each result as E / S / C / I using a fine-tuned BERT model
5. Displays results in a Streamlit UI with labels and scores

### ESCI labels meaning

| Label | Name | Example (query: "gaming mouse") |
|---|---|---|
| E | Exact | Logitech G502 Gaming Mouse |
| S | Substitute | Razer DeathAdder (similar product) |
| C | Complement | Mouse Pad XL (used alongside) |
| I | Irrelevant | Bluetooth Speaker |

### Why this project matters

Most student RAG projects stop at FAISS Top-K and feed to LLM. This project goes further:
- Two-stage retrieval (FAISS + Cross-Encoder)
- Multi-class relevance classification
- Full evaluation framework (Recall@K, Precision@K, nDCG)
- Production UI

---

## DATASET INFORMATION

### Source
GitHub: `https://github.com/amazon-science/esci-data`
Folder: `shopping_queries_dataset/`

### 3 files to download

**1. shopping_queries_dataset_examples.parquet** — training data
```
Columns:
- example_id        unique row ID
- query             search query string
- query_id          groups products under one query
- product_id        links to products file
- product_locale    "us" / "es" / "jp"
- esci_label        "E" / "S" / "C" / "I"
- small_version     1 or 0 (Task 1 ranking)
- large_version     1 or 0 (Task 2 classification)
- split             "train" or "test"
```

**2. shopping_queries_dataset_products.parquet** — product catalog
```
Columns:
- product_id
- product_title
- product_description
- product_bullet_point
- product_brand
- product_color
- product_locale
```

**3. shopping_queries_dataset_sources.csv** — metadata (ignore for this project)

### How files connect

```
examples.parquet              products.parquet
─────────────────             ─────────────────
query_id                       product_id
product_id  ─── merge ───→    product_title
product_locale ─── merge ──→  product_locale
esci_label                     product_brand
split                          product_description

JOIN ON: ['product_locale', 'product_id']  (both columns required)
```

### Dataset size (English only)

After filtering `product_locale == 'us'`:
- Examples: ~1.8M rows
- Products: ~480K unique products
- Both small_version and large_version subsets available

---

## FINAL FOLDER STRUCTURE

```
ESCI-Search-System/
│
├── data/
│   ├── raw/
│   │   ├── shopping_queries_dataset_examples.parquet
│   │   ├── shopping_queries_dataset_products.parquet
│   │   └── shopping_queries_dataset_sources.csv
│   │
│   ├── processed/
│   │   └── merged_dataset.parquet
│   │
│   └── embeddings/
│       ├── product_embeddings.npy
│       └── product_mapping.pkl
│
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_data.py
│   │   └── merge_data.py
│   │
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── generate_embeddings.py
│   │
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── build_faiss.py
│   │   └── retrieve.py
│   │
│   ├── reranking/
│   │   ├── __init__.py
│   │   └── cross_encoder.py
│   │
│   ├── classification/
│   │   ├── __init__.py
│   │   ├── train_classifier.py
│   │   └── predict.py
│   │
│   └── evaluation/
│       ├── __init__.py
│       └── metrics.py
│
├── models/
│   ├── faiss_index.bin
│   └── esci_classifier/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## TECHNOLOGY STACK

| Component | Tool | Why |
|---|---|---|
| Data loading | pandas + pyarrow | parquet support |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) | 384-dim, fast, accurate |
| Vector search | faiss-cpu (`IndexFlatL2`) | exact search, no GPU needed |
| Reranking | sentence-transformers CrossEncoder (`ms-marco-MiniLM-L-6-v2`) | proven on MS MARCO |
| Classification | HuggingFace transformers (`bert-base-uncased`) | standard NLP baseline |
| Evaluation | scikit-learn | nDCG, precision, recall |
| UI | streamlit | fast Python web UI |

---

## CRITICAL DESIGN RULES

### Rule 1 — Save expensive computations to disk
Embedding generation takes 15-20 minutes. FAISS index build takes 2-3 minutes. Classifier training takes 1-2 hours. Each of these MUST:
- Check if output file already exists on disk
- If yes → skip, print "already exists, delete to regenerate"
- If no → generate and save

### Rule 2 — English locale only
Filter `product_locale == 'us'` everywhere. Multilingual support is out of scope.

### Rule 3 — Amazon's exact merge
Always merge on BOTH `product_locale` AND `product_id`. Single-column merge gives wrong results.

```python
merged = pd.merge(
    examples, products,
    how='left',
    left_on=['product_locale', 'product_id'],
    right_on=['product_locale', 'product_id']
)
```

### Rule 4 — Classification scoring for nDCG
Amazon's official relevance mapping:
```python
LABEL_RELEVANCE = {"E": 4, "C": 3, "S": 2, "I": 1}
```

### Rule 5 — No retraining
Classifier training is expensive. Use checkpoint loading. If `models/esci_classifier/` exists, skip training.

### Rule 6 — Build in strict order
Do not skip ahead. Each step depends on the previous.

```
1. load_data.py       → inspect raw data
2. merge_data.py      → save merged_dataset.parquet
3. generate_embeddings.py → save .npy + .pkl
4. build_faiss.py     → save faiss_index.bin
5. retrieve.py        → test FAISS search
6. metrics.py         → evaluate retrieval
7. cross_encoder.py   → add reranking
8. train_classifier.py → train BERT
9. predict.py         → test classifier
10. app.py            → final Streamlit UI
```

---

## STEP-BY-STEP IMPLEMENTATION

### Step 0 — Setup

Create folder structure:
```bash
mkdir -p ESCI-Search-System/data/raw \
         ESCI-Search-System/data/processed \
         ESCI-Search-System/data/embeddings \
         ESCI-Search-System/src/data \
         ESCI-Search-System/src/embeddings \
         ESCI-Search-System/src/retrieval \
         ESCI-Search-System/src/reranking \
         ESCI-Search-System/src/classification \
         ESCI-Search-System/src/evaluation \
         ESCI-Search-System/models/esci_classifier
```

Create `requirements.txt`:
```
pandas>=2.0.0
numpy>=1.24.0
pyarrow>=14.0.0
sentence-transformers>=2.7.0
faiss-cpu>=1.7.4
transformers>=4.40.0
torch>=2.0.0
scikit-learn>=1.3.0
streamlit>=1.30.0
tqdm>=4.66.0
python-dotenv>=1.0.0
```

Create `.gitignore`:
```
data/raw/*.parquet
data/raw/*.csv
data/embeddings/
data/processed/
models/
__pycache__/
*.pyc
.env
.venv/
venv/
```

Install:
```bash
pip install -r requirements.txt
```

Add empty `__init__.py` to each `src/*/` folder.

---

### Step 1 — `src/data/load_data.py`

Purpose: Verify the dataset loaded correctly. Print shape, columns, sample rows.

```python
import pandas as pd

def load_data():
    examples = pd.read_parquet('data/raw/shopping_queries_dataset_examples.parquet')
    products = pd.read_parquet('data/raw/shopping_queries_dataset_products.parquet')

    print("=== EXAMPLES ===")
    print("Shape:", examples.shape)
    print("Columns:", examples.columns.tolist())
    print(examples[['query', 'product_id', 'esci_label', 'split']].head(5))

    print("\n=== PRODUCTS ===")
    print("Shape:", products.shape)
    print("Columns:", products.columns.tolist())
    print(products[['product_id', 'product_title', 'product_brand']].head(5))

    print("\n=== LABEL DISTRIBUTION ===")
    print(examples['esci_label'].value_counts())

    print("\n=== LOCALE DISTRIBUTION ===")
    print(examples['product_locale'].value_counts())

    return examples, products

if __name__ == "__main__":
    load_data()
```

Run: `python src/data/load_data.py`

Expected: prints shape (~2.6M, 9) and (~1M, 7).

---

### Step 2 — `src/data/merge_data.py`

Purpose: Join examples + products on BOTH columns. Filter US English only. Save.

```python
import pandas as pd
import os

def merge_data():
    output_path = 'data/processed/merged_dataset.parquet'

    if os.path.exists(output_path):
        print(f"{output_path} already exists. Skipping merge.")
        print("Delete file to regenerate.")
        return pd.read_parquet(output_path)

    examples = pd.read_parquet('data/raw/shopping_queries_dataset_examples.parquet')
    products = pd.read_parquet('data/raw/shopping_queries_dataset_products.parquet')

    merged = pd.merge(
        examples,
        products,
        how='left',
        left_on=['product_locale', 'product_id'],
        right_on=['product_locale', 'product_id']
    )

    # English only
    merged = merged[merged['product_locale'] == 'us']

    # Keep useful columns
    merged = merged[[
        'query', 'query_id', 'product_id',
        'product_title', 'product_brand',
        'product_description', 'esci_label',
        'small_version', 'large_version', 'split'
    ]]

    merged = merged.dropna(subset=['product_title', 'query'])

    os.makedirs('data/processed', exist_ok=True)
    merged.to_parquet(output_path, index=False)

    print(f"Saved {len(merged)} rows to {output_path}")
    print("\nSample:")
    print(merged[['query', 'product_title', 'esci_label']].head(5))

    return merged

if __name__ == "__main__":
    merge_data()
```

Run: `python src/data/merge_data.py`

---

### Step 3 — `src/embeddings/generate_embeddings.py`

Purpose: Embed product title + brand using `all-MiniLM-L6-v2`. Save vectors and product mapping. Skip if already done.

```python
import pandas as pd
import numpy as np
import pickle
import os
from sentence_transformers import SentenceTransformer

def generate_embeddings():
    emb_path = 'data/embeddings/product_embeddings.npy'
    map_path = 'data/embeddings/product_mapping.pkl'

    if os.path.exists(emb_path) and os.path.exists(map_path):
        print("Embeddings already exist. Skipping.")
        print(f"Delete {emb_path} to regenerate.")
        return

    products = pd.read_parquet(
        'data/raw/shopping_queries_dataset_products.parquet'
    )
    products = products[products['product_locale'] == 'us'].copy()
    products = products.dropna(subset=['product_title'])

    products['text'] = (
        products['product_title'].fillna('') + ' ' +
        products['product_brand'].fillna('')
    ).str.strip()

    print(f"Generating embeddings for {len(products)} products...")
    print("This takes 15-20 minutes on CPU.")

    model = SentenceTransformer('all-MiniLM-L6-v2')

    embeddings = model.encode(
        products['text'].tolist(),
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    os.makedirs('data/embeddings', exist_ok=True)

    np.save(emb_path, embeddings)

    mapping = products[['product_id', 'product_title']].reset_index(drop=True)
    with open(map_path, 'wb') as f:
        pickle.dump(mapping, f)

    print(f"Embedding shape: {embeddings.shape}")
    print(f"Mapping size:    {len(mapping)}")
    print(f"Saved to:        {emb_path}")

if __name__ == "__main__":
    generate_embeddings()
```

Run: `python src/embeddings/generate_embeddings.py`

---

### Step 4 — `src/retrieval/build_faiss.py`

Purpose: Build FAISS index from saved embeddings. Save to disk.

```python
import numpy as np
import faiss
import os

def build_index():
    index_path = 'models/faiss_index.bin'

    if os.path.exists(index_path):
        print(f"{index_path} already exists. Skipping.")
        return

    print("Loading embeddings...")
    embeddings = np.load('data/embeddings/product_embeddings.npy')
    embeddings = embeddings.astype('float32')

    dimension = embeddings.shape[1]
    print(f"Building FAISS. Dimension={dimension}, Vectors={len(embeddings)}")

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    os.makedirs('models', exist_ok=True)
    faiss.write_index(index, index_path)

    print(f"Index built with {index.ntotal} vectors")
    print(f"Saved to {index_path}")

if __name__ == "__main__":
    build_index()
```

Run: `python src/retrieval/build_faiss.py`

---

### Step 5 — `src/retrieval/retrieve.py`

Purpose: Search the FAISS index given a query. Return Top K products.

```python
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer

# Load once when module is imported
_model = None
_index = None
_products = None

def _init():
    global _model, _index, _products
    if _model is None:
        print("Loading model and index...")
        _model = SentenceTransformer('all-MiniLM-L6-v2')
        _index = faiss.read_index('models/faiss_index.bin')
        with open('data/embeddings/product_mapping.pkl', 'rb') as f:
            _products = pickle.load(f)
        print(f"Ready. {_index.ntotal} products indexed.")

def search(query, top_k=100):
    _init()
    query_vec = _model.encode([query], convert_to_numpy=True).astype('float32')
    distances, indices = _index.search(query_vec, top_k)

    results = _products.iloc[indices[0]].copy()
    results['faiss_score'] = distances[0]
    return results.reset_index(drop=True)

if __name__ == "__main__":
    query = "gaming mouse"
    results = search(query, top_k=10)
    print(f"\nQuery: '{query}'")
    print(results[['product_title', 'faiss_score']])
```

Run: `python src/retrieval/retrieve.py`

Expected: Top 10 product titles for "gaming mouse".

---

### Step 6 — `src/evaluation/metrics.py`

Purpose: Measure retrieval quality using Recall@K, Precision@K, nDCG.

```python
import pandas as pd
import numpy as np
import sys
sys.path.append('src/retrieval')
from retrieve import search

LABEL_RELEVANCE = {"E": 4, "C": 3, "S": 2, "I": 1}

def dcg(relevances):
    return sum(rel / np.log2(i + 2) for i, rel in enumerate(relevances))

def ndcg_at_k(retrieved_labels, ideal_labels, k):
    retrieved_dcg = dcg(retrieved_labels[:k])
    ideal_dcg = dcg(sorted(ideal_labels, reverse=True)[:k])
    return retrieved_dcg / ideal_dcg if ideal_dcg > 0 else 0

def evaluate(top_k=10, num_queries=100):
    merged = pd.read_parquet('data/processed/merged_dataset.parquet')
    test = merged[merged['split'] == 'test']

    queries = test['query'].unique()[:num_queries]

    recall_scores = []
    precision_scores = []
    ndcg_scores = []

    for query in queries:
        query_data = test[test['query'] == query]

        # Ground truth labels per product
        truth = dict(zip(
            query_data['product_id'],
            query_data['esci_label'].map(LABEL_RELEVANCE)
        ))

        relevant = set(
            query_data[query_data['esci_label'] == 'E']['product_id'].tolist()
        )

        if not relevant:
            continue

        results = search(query, top_k=top_k)
        retrieved_ids = results['product_id'].tolist()

        # Recall
        hit = len(relevant & set(retrieved_ids))
        recall_scores.append(hit / len(relevant))

        # Precision
        precision_scores.append(hit / top_k)

        # nDCG
        retrieved_labels = [truth.get(pid, 0) for pid in retrieved_ids]
        ideal_labels = list(truth.values())
        ndcg_scores.append(ndcg_at_k(retrieved_labels, ideal_labels, top_k))

    print(f"\n=== Retrieval Evaluation ({len(recall_scores)} queries) ===")
    print(f"Recall@{top_k}:    {np.mean(recall_scores):.4f}")
    print(f"Precision@{top_k}: {np.mean(precision_scores):.4f}")
    print(f"nDCG@{top_k}:      {np.mean(ndcg_scores):.4f}")

if __name__ == "__main__":
    evaluate(top_k=10, num_queries=100)
```

Run: `python src/evaluation/metrics.py`

---

### Step 7 — `src/reranking/cross_encoder.py`

Purpose: Rerank FAISS results using Cross-Encoder. More accurate.

```python
from sentence_transformers import CrossEncoder
import sys
sys.path.append('src/retrieval')

_model = None

def _init():
    global _model
    if _model is None:
        print("Loading Cross-Encoder...")
        _model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def rerank(query, products_df, top_k=20):
    _init()
    pairs = [[query, title] for title in products_df['product_title']]
    scores = _model.predict(pairs)

    products_df = products_df.copy()
    products_df['rerank_score'] = scores
    products_df = products_df.sort_values('rerank_score', ascending=False)
    return products_df.head(top_k).reset_index(drop=True)

if __name__ == "__main__":
    from retrieve import search

    query = "gaming mouse"
    print(f"\nQuery: '{query}'")
    print("\n--- Before reranking (FAISS) ---")
    candidates = search(query, top_k=100)
    print(candidates[['product_title']].head(10))

    print("\n--- After reranking (Cross-Encoder) ---")
    reranked = rerank(query, candidates, top_k=10)
    print(reranked[['product_title', 'rerank_score']])
```

Run: `python src/reranking/cross_encoder.py`

---

### Step 8 — `src/classification/train_classifier.py`

Purpose: Train BERT to predict E/S/C/I from (query, product_title) pairs.

```python
import pandas as pd
import torch
import os
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

LABEL_MAP = {"E": 0, "S": 1, "C": 2, "I": 3}
MODEL_DIR = 'models/esci_classifier'

class ESCIDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=128):
        self.texts = (df['query'] + ' [SEP] ' + df['product_title']).tolist()
        self.labels = df['esci_label'].map(LABEL_MAP).tolist()
        self.encodings = tokenizer(
            self.texts,
            truncation=True,
            padding=True,
            max_length=max_len
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        'accuracy': accuracy_score(labels, preds),
        'f1_macro': f1_score(labels, preds, average='macro'),
        'f1_micro': f1_score(labels, preds, average='micro')
    }

def train():
    if os.path.exists(os.path.join(MODEL_DIR, 'config.json')):
        print(f"Classifier already trained at {MODEL_DIR}. Skipping.")
        print(f"Delete folder to retrain.")
        return

    merged = pd.read_parquet('data/processed/merged_dataset.parquet')
    df = merged[merged['large_version'] == 1]
    df = df.dropna(subset=['query', 'product_title', 'esci_label'])

    # Sample for faster training. Increase for better results.
    train_df = df[df['split'] == 'train'].sample(50000, random_state=42)
    val_df   = df[df['split'] == 'test'].sample(10000, random_state=42)

    print(f"Train: {len(train_df)}, Val: {len(val_df)}")
    print("\nLabel distribution:")
    print(train_df['esci_label'].value_counts())

    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    train_ds = ESCIDataset(train_df, tokenizer)
    val_ds = ESCIDataset(val_df, tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        'bert-base-uncased', num_labels=4
    )

    args = TrainingArguments(
        output_dir=MODEL_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='f1_macro',
        logging_steps=200,
        save_total_limit=1
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics
    )

    trainer.train()
    trainer.save_model(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    print(f"\nClassifier saved to {MODEL_DIR}")

if __name__ == "__main__":
    train()
```

Run: `python src/classification/train_classifier.py`

Takes 1-2 hours on CPU, 20-30 minutes on GPU.

---

### Step 9 — `src/classification/predict.py`

Purpose: Load trained model. Predict label for query + product.

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABEL_MAP_REVERSE = {0: "E", 1: "S", 2: "C", 3: "I"}
LABEL_NAMES = {
    "E": "Exact",
    "S": "Substitute",
    "C": "Complement",
    "I": "Irrelevant"
}
MODEL_DIR = 'models/esci_classifier'

_tokenizer = None
_model = None

def _init():
    global _tokenizer, _model
    if _tokenizer is None:
        print("Loading classifier...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        _model.eval()

def predict(query, product_title):
    _init()
    text = f"{query} [SEP] {product_title}"
    inputs = _tokenizer(
        text,
        return_tensors='pt',
        truncation=True,
        max_length=128
    )
    with torch.no_grad():
        outputs = _model(**inputs)

    predicted = torch.argmax(outputs.logits, dim=1).item()
    label = LABEL_MAP_REVERSE[predicted]
    return label, LABEL_NAMES[label]

def predict_batch(query, product_titles):
    _init()
    texts = [f"{query} [SEP] {t}" for t in product_titles]
    inputs = _tokenizer(
        texts,
        return_tensors='pt',
        truncation=True,
        padding=True,
        max_length=128
    )
    with torch.no_grad():
        outputs = _model(**inputs)

    preds = torch.argmax(outputs.logits, dim=1).tolist()
    return [LABEL_MAP_REVERSE[p] for p in preds]

if __name__ == "__main__":
    test_pairs = [
        ("gaming mouse", "Logitech G502 Hero Gaming Mouse"),
        ("gaming mouse", "Mouse Pad XL Extended"),
        ("gaming mouse", "Razer DeathAdder V2"),
        ("gaming mouse", "Bluetooth Speaker JBL"),
    ]

    for query, product in test_pairs:
        label, name = predict(query, product)
        print(f"'{query}' + '{product}' → {label} ({name})")
```

Run: `python src/classification/predict.py`

---

### Step 10 — `app.py` (Streamlit UI)

Purpose: Full end-to-end pipeline in a web interface.

```python
import streamlit as st
import sys
sys.path.append('src/retrieval')
sys.path.append('src/reranking')
sys.path.append('src/classification')

from retrieve import search
from cross_encoder import rerank
from predict import predict_batch

st.set_page_config(
    page_title="ESCI Product Search",
    layout="wide",
    page_icon="🛍️"
)

st.title("Amazon ESCI Product Search")
st.markdown("Search products and see E/S/C/I relevance labels")

LABEL_INFO = {
    "E": ("🟢", "Exact", "green"),
    "S": ("🟡", "Substitute", "orange"),
    "C": ("🔵", "Complement", "blue"),
    "I": ("🔴", "Irrelevant", "red")
}

with st.sidebar:
    st.header("Settings")
    top_faiss = st.slider("FAISS Top-K", 50, 200, 100, 10)
    top_rerank = st.slider("Reranker Top-K", 5, 50, 20, 5)
    st.markdown("---")
    st.caption("Pipeline: FAISS → Cross-Encoder → BERT Classifier")

query = st.text_input(
    "Search query:",
    placeholder="gaming mouse",
    label_visibility="collapsed"
)

if query:
    with st.spinner("Stage 1 — FAISS retrieval..."):
        candidates = search(query, top_k=top_faiss)

    with st.spinner("Stage 2 — Cross-Encoder reranking..."):
        reranked = rerank(query, candidates, top_k=top_rerank)

    with st.spinner("Stage 3 — ESCI classification..."):
        labels = predict_batch(query, reranked['product_title'].tolist())
        reranked['esci_label'] = labels

    st.subheader(f"Results for: \"{query}\"")

    # Distribution
    counts = reranked['esci_label'].value_counts()
    cols = st.columns(4)
    for i, (label, (emoji, name, color)) in enumerate(LABEL_INFO.items()):
        with cols[i]:
            count = int(counts.get(label, 0))
            st.metric(f"{emoji} {name}", count)

    st.markdown("---")

    # Results
    for _, row in reranked.iterrows():
        label = row['esci_label']
        emoji, name, color = LABEL_INFO[label]

        c1, c2, c3 = st.columns([6, 2, 2])
        with c1:
            st.markdown(f"**{row['product_title']}**")
        with c2:
            st.caption(f"Score: {row['rerank_score']:.3f}")
        with c3:
            st.markdown(f":{color}[{emoji} {label} — {name}]")
        st.divider()
else:
    st.info("Type a search query above to get started.")
```

Run: `streamlit run app.py`

---

## EXECUTION ORDER (CHEAT SHEET)

```bash
# Setup once
pip install -r requirements.txt

# Step 1 — Inspect data
python src/data/load_data.py

# Step 2 — Merge dataset
python src/data/merge_data.py

# Step 3 — Generate embeddings (15-20 mins)
python src/embeddings/generate_embeddings.py

# Step 4 — Build FAISS index (2-3 mins)
python src/retrieval/build_faiss.py

# Step 5 — Test retrieval
python src/retrieval/retrieve.py

# Step 6 — Evaluate retrieval
python src/evaluation/metrics.py

# Step 7 — Test reranking
python src/reranking/cross_encoder.py

# Step 8 — Train classifier (1-2 hrs CPU / 20-30 mins GPU)
python src/classification/train_classifier.py

# Step 9 — Test classifier
python src/classification/predict.py

# Step 10 — Launch UI
streamlit run app.py
```

---

## TESTING CHECKPOINTS

After each step, verify before moving on:

**After Step 1:** Both parquet files load. Example shape ~ (2.6M, 9). Products shape ~ (1M, 7).

**After Step 2:** `data/processed/merged_dataset.parquet` exists. Contains `query`, `product_title`, `esci_label` columns.

**After Step 3:** `data/embeddings/product_embeddings.npy` exists. Shape ~ (480000, 384).

**After Step 4:** `models/faiss_index.bin` exists. Size ~500MB.

**After Step 5:** Running with `"gaming mouse"` returns 10 results containing actual gaming products.

**After Step 6:** Recall@10 > 0.3, nDCG@10 > 0.5.

**After Step 7:** Reranked results visibly better than raw FAISS results.

**After Step 8:** `models/esci_classifier/config.json` exists. Eval f1_macro > 0.4.

**After Step 9:** Test pairs print correct labels (gaming mouse + Logitech G502 → E).

**After Step 10:** Streamlit UI opens, accepts queries, shows labeled results.

---

## TROUBLESHOOTING

**Problem:** Out of memory during embedding generation
**Fix:** Reduce `batch_size` from 64 to 32 or 16 in `generate_embeddings.py`.

**Problem:** Training crashes on CPU
**Fix:** Reduce `per_device_train_batch_size` from 16 to 8 in `train_classifier.py`.

**Problem:** FAISS results look random
**Fix:** Check that embeddings and FAISS index use the same `dtype = float32`.

**Problem:** Cross-Encoder is slow
**Fix:** Normal. It processes pairs sequentially. Reduce reranker top_k input.

**Problem:** Classifier predictions are biased toward "I"
**Fix:** Dataset is imbalanced. Add `class_weight` or oversample E/S/C in training.

**Problem:** Streamlit can't import modules
**Fix:** Run from project root. Verify `sys.path.append('src/retrieval')` lines.

---

## EVALUATION TARGETS

Expected baseline numbers (for the reduced English subset):

| Metric | Stage | Target |
|---|---|---|
| Recall@10 (FAISS only) | retrieval | 0.50+ |
| Precision@10 (FAISS only) | retrieval | 0.40+ |
| nDCG@10 (FAISS only) | retrieval | 0.65+ |
| nDCG@10 (FAISS + reranking) | reranking | 0.75+ |
| Classifier Macro F1 | classification | 0.40+ |
| Classifier Micro F1 | classification | 0.65+ |

Amazon's published baseline for Task 1 nDCG = 0.83 (using fine-tuned Cross-Encoder).

---

## README.md TEMPLATE

```markdown
# ESCI Product Search System

Amazon-style product search using the Amazon ESCI dataset with FAISS retrieval, Cross-Encoder reranking, and ESCI relevance classification.

## Architecture

User Query → FAISS (Top 100) → Cross-Encoder (Top 20) → BERT Classifier (E/S/C/I) → Streamlit UI

## Setup

\`\`\`bash
pip install -r requirements.txt
\`\`\`

Download dataset from https://github.com/amazon-science/esci-data and place in `data/raw/`.

## Run

\`\`\`bash
# One-time setup
python src/data/merge_data.py
python src/embeddings/generate_embeddings.py
python src/retrieval/build_faiss.py
python src/classification/train_classifier.py

# Launch UI
streamlit run app.py
\`\`\`

## Components

- FAISS retrieval with `all-MiniLM-L6-v2` embeddings
- Cross-Encoder reranking with `ms-marco-MiniLM-L-6-v2`
- BERT-based ESCI classifier
- Evaluation: Recall@K, Precision@K, nDCG@K
- Streamlit UI with live results

## Dataset

Amazon ESCI Shopping Queries Dataset (2.6M query-product pairs, English subset used).
```

---

## INSTRUCTIONS FOR CLAUDE CODE

1. Read this entire file before starting
2. Build files in the exact order shown in steps 0-10
3. After each file, verify it runs and produces expected output
4. Save expensive computations to disk and skip if exists
5. Do not modify the merge keys (`product_locale` + `product_id`)
6. Do not change the label mapping (E=0, S=1, C=2, I=3)
7. Do not skip the evaluation step
8. Use the exact model names specified in the technology stack
9. Ask the user to confirm dataset is downloaded before Step 1
10. Print progress messages so the user knows what's happening

When done, the user should be able to:
- Run `streamlit run app.py`
- Type "gaming mouse" or any product query
- See ranked results with E/S/C/I labels in real-time
