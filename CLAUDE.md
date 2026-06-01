# Claude Code Autonomous Execution Guide

## Project Context

This is the **ESCI Search System** — an Amazon-style product search pipeline that:
1. Embeds 480K products using Sentence Transformers
2. Searches via FAISS (exact match, top 100)
3. Reranks using Cross-Encoder (top 20)
4. Classifies relevance (E/S/C/I) with BERT
5. Displays results in Streamlit UI

**Official Source:** https://github.com/amazon-science/esci-data

---

## Current State

✅ **COMPLETE:**
- Folder structure (10 directories)
- All 9 Python modules (Steps 1-10)
- Dataset files copied (1.08 GB in `data/raw/`)
- Shell scripts (Windows + Linux)
- Official Amazon baseline integration
- Comprehensive documentation

❌ **NOT RUN YET:**
- Python dependencies not installed
- Pipeline steps not executed
- Models not trained

---

## FULL AUTONOMOUS PROMPT

### For Claude Code / Claude API / Direct Execution

Copy this entire prompt:

```
You are building an Amazon ESCI product search system from a complete project blueprint.

PROJECT LOCATION: e:\ESCI_Project\

CURRENT STATE:
- Folder structure: COMPLETE ✓
- Dataset files: COPIED (data/raw/*.parquet) ✓
- Python code: WRITTEN (src/data, src/embeddings, src/retrieval, src/reranking, src/classification, src/evaluation) ✓
- Shell scripts: CREATED (run_step*.bat, run_all_steps.sh) ✓
- Documentation: COMPLETE (README.md, COLAB_SETUP.md, etc.) ✓

WHAT TO DO:
1. Install dependencies from requirements.txt
2. Run Steps 1-10 in order (see EXECUTION ORDER below)
3. After each step, verify output before proceeding
4. Stop at any error and report it clearly

EXECUTION ORDER (Strict order required):
Step 1:  python src/data/load_data.py
Step 2:  python src/data/merge_data.py
Step 3:  python src/embeddings/generate_embeddings.py
Step 4:  python src/retrieval/build_faiss.py
Step 5:  python src/retrieval/retrieve.py
Step 6:  python src/evaluation/metrics.py
Step 7:  python src/reranking/cross_encoder.py
Step 8:  python src/classification/train_classifier.py
Step 9:  python src/classification/predict.py
Step 10: streamlit run app.py

TESTING CHECKPOINTS (After each step, verify):
✓ Step 1: Both parquet files load. Print shapes (2.6M, 9) and (1M, 7)
✓ Step 2: merged_dataset.parquet exists with columns: query, product_title, esci_label
✓ Step 3: product_embeddings.npy exists, shape ~(480000, 384)
✓ Step 4: faiss_index.bin exists, size ~500MB
✓ Step 5: Returns 10 products for "gaming mouse" (actual gaming products)
✓ Step 6: Recall@10 > 0.3, nDCG@10 > 0.5
✓ Step 7: Reranked results better than raw FAISS
✓ Step 8: models/esci_classifier/ exists, training metrics show f1 > 0.4
✓ Step 9: Test pairs work (gaming mouse + Logitech → E)
✓ Step 10: Streamlit opens and accepts queries

CRITICAL RULES:
1. Run from project root: cd e:\ESCI_Project\
2. Always check if file exists before re-generating (code handles this)
3. Do NOT skip steps or run out of order
4. Stop immediately if any error occurs
5. Report final status clearly

ESTIMATED TIME:
- Step 1-2: 5 minutes
- Step 3 (embeddings): 15-20 minutes (slower on CPU)
- Step 4-7: 10 minutes
- Step 8 (training): 1-2 hours on CPU (SLOW!) or use GPU/Colab
- Step 9-10: 5 minutes
TOTAL: 2-3 hours on CPU (use Colab for 50 mins with free GPU)

ENVIRONMENT:
- Working directory: e:\ESCI_Project\
- Python version: 3.8+
- Hardware: CPU is slow for Steps 3 & 8 (see COLAB_SETUP.md for GPU option)

OUTPUT FORMAT:
For each step:
- Step N: [Description]
  Status: ✓ PASS or ❌ FAIL
  Output: [Key metrics/files created]
  Next: [What comes next]

FINAL SUCCESS CRITERIA:
✓ All 10 steps executed
✓ models/esci_classifier/ contains trained BERT
✓ models/faiss_index.bin exists
✓ data/processed/merged_dataset.parquet exists
✓ data/embeddings/product_embeddings.npy exists
✓ Streamlit UI launches without errors
✓ Search for "gaming mouse" returns relevant products with E/S/C/I labels

DOCUMENTATION:
- Full spec: ESCI_PROJECT_PROMPT.md
- Quick start: QUICK_START.md
- Colab instructions: COLAB_SETUP.md
- Time breakdown: TIME_ESTIMATION.md
- Hybrid approach: HYBRID_APPROACH.md

BEGIN EXECUTION NOW.
Report progress after each step.
Stop and report any errors.
```

---

## Alternative: Bash Script Version

If you prefer a shell script that runs everything:

```bash
#!/bin/bash

cd /path/to/ESCI_Project

echo "Installing dependencies..."
pip install -r requirements.txt

echo "Running pipeline..."
python src/data/load_data.py
python src/data/merge_data.py
python src/embeddings/generate_embeddings.py
python src/retrieval/build_faiss.py
python src/retrieval/retrieve.py
python src/evaluation/metrics.py
python src/reranking/cross_encoder.py
python src/classification/train_classifier.py
python src/classification/predict.py

echo "All steps complete! Launch UI:"
echo "streamlit run app.py"
```

---

## For Claude API (Anthropic SDK)

Use this system prompt:

```python
system_prompt = """
You are an autonomous AI assistant executing an ML pipeline.
Project: ESCI Search System (Amazon product search with relevance classification)
Location: e:\ESCI_Project\

Tasks:
1. Install dependencies: pip install -r requirements.txt
2. Execute 10 pipeline steps in strict order
3. Verify output after each step
4. Report progress and any errors
5. Do NOT skip steps or change order

Steps:
1. Load data: python src/data/load_data.py
2. Merge: python src/data/merge_data.py
3. Embeddings: python src/embeddings/generate_embeddings.py
4. FAISS: python src/retrieval/build_faiss.py
5. Retrieve: python src/retrieval/retrieve.py
6. Evaluate: python src/evaluation/metrics.py
7. Rerank: python src/reranking/cross_encoder.py
8. Train: python src/classification/train_classifier.py
9. Predict: python src/classification/predict.py
10. UI: streamlit run app.py

Success = All 10 complete + Streamlit launches
Error = Report immediately and stop
"""
```

---

## For GitHub Actions CI/CD

Create `.github/workflows/esci-pipeline.yml`:

```yaml
name: ESCI Pipeline

on: [push, workflow_dispatch]

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      
      - name: Set up Python
        uses: actions/setup-python@v2
        with:
          python-version: '3.10'
      
      - name: Install dependencies
        run: pip install -r requirements.txt
      
      - name: Step 1 - Load data
        run: python src/data/load_data.py
      
      - name: Step 2 - Merge
        run: python src/data/merge_data.py
      
      - name: Step 3 - Embeddings
        run: python src/embeddings/generate_embeddings.py
      
      - name: Step 4 - FAISS
        run: python src/retrieval/build_faiss.py
      
      - name: Step 5 - Retrieve
        run: python src/retrieval/retrieve.py
      
      - name: Step 6 - Evaluate
        run: python src/evaluation/metrics.py
      
      - name: Step 7 - Rerank
        run: python src/reranking/cross_encoder.py
      
      - name: Step 8 - Train
        run: python src/classification/train_classifier.py
      
      - name: Step 9 - Predict
        run: python src/classification/predict.py
      
      - name: Upload models
        uses: actions/upload-artifact@v2
        with:
          name: trained-models
          path: models/
```

---

## For Docker Containerization

`Dockerfile`:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run all steps
RUN python src/data/load_data.py && \
    python src/data/merge_data.py && \
    python src/embeddings/generate_embeddings.py && \
    python src/retrieval/build_faiss.py && \
    python src/retrieval/retrieve.py && \
    python src/evaluation/metrics.py && \
    python src/reranking/cross_encoder.py && \
    python src/classification/train_classifier.py && \
    python src/classification/predict.py

CMD ["streamlit", "run", "app.py"]
```

Build: `docker build -t esci-search .`
Run: `docker run -p 8501:8501 esci-search`

---

## For Google Colab (Already Provided)

See: `COLAB_QUICK_START.py`

Just paste into Colab cell and run!

---

## Minimum Viable Prompt (Quick Version)

If you want just the essentials:

```
ESCI Search System - Autonomous Pipeline Execution

Project: e:\ESCI_Project\
Task: Run 10-step ML pipeline for Amazon product search

Execute in order:
1. pip install -r requirements.txt
2. python src/data/load_data.py
3. python src/data/merge_data.py
4. python src/embeddings/generate_embeddings.py
5. python src/retrieval/build_faiss.py
6. python src/retrieval/retrieve.py
7. python src/evaluation/metrics.py
8. python src/reranking/cross_encoder.py
9. python src/classification/train_classifier.py
10. streamlit run app.py

Verify each step produces expected output.
Report progress and errors.
Do not skip steps.
```

---

## How to Use These Prompts

### Option 1: Claude Code CLI
```bash
claude-code --prompt "$(cat CLAUDE.md)"
```

### Option 2: Claude Code IDE Extension
1. Paste into Claude Code panel
2. Click "Run"

### Option 3: Claude API (Python)
```python
from anthropic import Anthropic

client = Anthropic()
response = client.messages.create(
    model="claude-3-5-sonnet-20241022",
    max_tokens=4096,
    system=open('CLAUDE.md').read(),
    messages=[
        {"role": "user", "content": "Start executing the pipeline"}
    ]
)
print(response.content[0].text)
```

### Option 4: Direct Chat
Copy the full prompt into Claude.ai and ask it to execute

---

## Expected Output

Claude should report something like:

```
Step 1: Load Data
Status: ✓ PASS
Output: Examples shape (2641882, 9), Products shape (1126524, 7)
Next: Step 2 - Merge Dataset

Step 2: Merge Dataset
Status: ✓ PASS
Output: Merged dataset: 1854725 rows, saved to data/processed/merged_dataset.parquet
Next: Step 3 - Generate Embeddings

[... continues for all 10 steps ...]

FINAL STATUS: ✓ ALL COMPLETE
- FAISS index: models/faiss_index.bin (500 MB)
- Classifier: models/esci_classifier/ (trained)
- Embeddings: data/embeddings/product_embeddings.npy (1.9 GB)
- Ready: Launch UI with "streamlit run app.py"
```

---

## Troubleshooting Autonomous Execution

If Claude Code encounters issues:

1. **OOM (Out of Memory)**
   - Edit `batch_size=64` → `32` in generate_embeddings.py
   - Edit `per_device_train_batch_size=16` → `8` in train_classifier.py

2. **Module not found**
   - Ensure `pip install -r requirements.txt` succeeded
   - Check Python path includes src/

3. **FAISS returns random results**
   - Verify embeddings dtype is float32
   - Check FAISS index was built with correct dimension

4. **Classifier prediction fails**
   - Ensure Step 8 training completed
   - Check models/esci_classifier/config.json exists

---

## When to Use GPU/Colab Instead

If running locally and time is critical:

```
Step 3 (Embeddings): 15-20 mins CPU → 8 mins GPU
Step 8 (Training): 1-2 hours CPU → 15 mins GPU

Total: 2-3 hours → 50 minutes

→ Use Google Colab FREE for 50 minutes with free T4 GPU
See: COLAB_SETUP.md
```

---

## Summary

This CLAUDE.md file provides complete prompts for:
- ✓ Claude Code CLI
- ✓ Claude Code IDE Extension
- ✓ Claude API (Anthropic SDK)
- ✓ Direct chat
- ✓ GitHub Actions CI/CD
- ✓ Docker containers
- ✓ Google Colab

Choose the one that fits your workflow!

**All prompts follow the same execution order and verification steps.**

---

**Ready to run autonomously?**

Pick your platform and use the corresponding prompt above!
