# ⏱️ Time Estimation for ESCI Pipeline

Complete breakdown of how long each step takes on different hardware.

---

## 📊 Quick Summary

| Environment | Total Time | Bottleneck |
|---|---|---|
| **Local CPU** | ~**2.5 - 3 hours** | Step 3 (embeddings) + Step 8 (training) |
| **Local GPU** | ~**45-60 mins** | Step 8 (training 15-20 mins) |
| **Google Colab** | ~**40-50 mins** | Step 8 (training 15-20 mins) + downloads |
| **Very Fast** (skip training) | ~**30 mins** | If using pretrained classifier |

---

## 🖥️ LOCAL MACHINE (CPU)

```
Step 1: Load data                    1 min
Step 2: Merge dataset                2-3 mins
Step 3: Generate embeddings          ⏳ 15-20 MINS (SLOW)
Step 4: Build FAISS index            2-3 mins
Step 5: Test retrieval               1 min
Step 6: Evaluate metrics             2-3 mins
Step 7: Test reranking               2-3 mins
Step 8: Train classifier             ⏳ 1-2 HOURS (VERY SLOW)
Step 9: Test classifier              1 min
Step 10: Launch Streamlit            instant

────────────────────────────────────
TOTAL: ~2.5 - 3 HOURS
```

**Waiting time:** 90% of time in Step 3 & 8

---

## 🎮 LOCAL MACHINE (GPU - NVIDIA/Apple Silicon)

```
Step 1: Load data                    1 min
Step 2: Merge dataset                2-3 mins
Step 3: Generate embeddings          ⏳ 8-10 MINS (FAST)
Step 4: Build FAISS index            2-3 mins
Step 5: Test retrieval               1 min
Step 6: Evaluate metrics             2-3 mins
Step 7: Test reranking               2-3 mins
Step 8: Train classifier             ⏳ 15-25 MINS (MODERATE)
Step 9: Test classifier              1 min
Step 10: Launch Streamlit            instant

────────────────────────────────────
TOTAL: ~45-60 MINS
```

**Speed improvement:** ~3-4x faster than CPU

---

## ☁️ GOOGLE COLAB (FREE T4 GPU)

```
Setup & Installation                 3-5 mins (first time only)
Step 1: Load data                    2 mins (from Drive)
Step 2: Merge dataset                3-4 mins
Step 3: Generate embeddings          ⏳ 8-10 MINS (GPU acceleration)
Step 4: Build FAISS index            2-3 mins
Step 5: Test retrieval               1-2 mins
Step 6: Evaluate metrics             2-3 mins
Step 7: Test reranking               2-3 mins
Step 8: Train classifier             ⏳ 15-20 MINS (T4 GPU)
Step 9: Test classifier              1-2 mins
Step 10: Launch Streamlit            instant (or via tunnel)

────────────────────────────────────
TOTAL: ~40-50 MINS
```

**Best option:** Free, no setup, fastest training

---

## 🚀 GOOGLE COLAB PRO (P100/V100 GPU)

```
Same as above BUT:
Step 3: Generate embeddings          5-8 MINS (faster GPU)
Step 8: Train classifier             8-12 MINS (better GPU)

────────────────────────────────────
TOTAL: ~35-45 MINS
```

**Cost:** $10/month for faster GPU

---

## ⚡ ALTERNATIVE: SKIP CLASSIFIER TRAINING

If you want **fastest results** and don't need custom training:

```
Step 1: Load data                    1 min
Step 2: Merge dataset                2-3 mins
Step 3: Generate embeddings          8-20 mins (depends on HW)
Step 4: Build FAISS index            2-3 mins
Step 5: Test retrieval               1 min
Step 6: Evaluate metrics             2-3 mins
Step 7: Test reranking               2-3 mins
Step 8: SKIP (use pretrained)        0 mins
Step 9: SKIP
Step 10: Launch Streamlit            instant

────────────────────────────────────
TOTAL: ~25-35 MINS
```

**Trade-off:** Use pretrained classifier instead of training

---

## 📈 DETAILED BREAKDOWN BY STEP

### Step 1: Load Data
- **CPU**: 1 min
- **GPU**: 1 min
- **Colab**: 2 mins (Drive I/O)
- **Task**: Read 2 parquet files, print stats

### Step 2: Merge Dataset
- **CPU**: 2-3 mins
- **GPU**: 2-3 mins
- **Colab**: 3-4 mins (Drive I/O)
- **Task**: Join 2.6M examples + 1M products

### Step 3: Generate Embeddings ⏳
- **CPU**: 15-20 mins ← **BOTTLENECK**
- **GPU (local)**: 8-10 mins (2-3x faster)
- **Colab T4**: 8-10 mins (free)
- **Colab P100**: 5-8 mins
- **Task**: Embed 480K products with Sentence Transformers

**Why slow?**
- 480,000 products to encode
- Each encoding takes ~0.02-0.05 seconds
- Sequential batch processing
- Model download on first run (~400MB)

**Optimization tips:**
- Reduce batch size if OOM: `batch_size=64` → `32`
- Use GPU (3-4x faster)
- Second run: faster (no download)

### Step 4: Build FAISS Index
- **CPU**: 2-3 mins
- **GPU**: 2-3 mins (minimal difference)
- **Colab**: 2-3 mins
- **Task**: Build IndexFlatL2 with 480K vectors

### Step 5: Test Retrieval
- **CPU**: 1 min
- **GPU**: 1 min
- **Colab**: 1-2 mins
- **Task**: Run one FAISS search query

### Step 6: Evaluate Metrics
- **CPU**: 2-3 mins
- **GPU**: 2-3 mins
- **Colab**: 2-3 mins
- **Task**: Evaluate 100 queries, compute nDCG/Recall/Precision

### Step 7: Test Reranking
- **CPU**: 2-3 mins
- **GPU**: 2-3 mins
- **Colab**: 2-3 mins
- **Task**: Cross-Encoder rerank 100 candidates

### Step 8: Train Classifier ⏳
- **CPU**: 1-2 HOURS ← **BOTTLENECK**
- **GPU (local)**: 15-25 mins (4-6x faster!)
- **Colab T4**: 15-20 mins
- **Colab P100**: 8-12 mins
- **Task**: Train BERT on 50K examples, 3 epochs

**Why slow on CPU?**
- 50,000 training examples
- 3 epochs = 150,000 forward passes
- BERT has 110M parameters
- Gradient computation is expensive

**Optimization tips:**
- **Use GPU** (essential for this step)
- Reduce batch size if OOM: `16` → `8`
- Reduce samples: `50000` → `25000`
- Reduce epochs: `3` → `2`
- Use Colab (free GPU!) instead of local CPU

### Step 9: Test Classifier
- **CPU**: 1 min
- **GPU**: 1 min
- **Colab**: 1-2 mins
- **Task**: Run 8 classification predictions

### Step 10: Launch Streamlit
- **All**: instant
- **Task**: Start web server

---

## 🎯 Recommended Setups

### Option 1: Quick Demo (30 mins) ⭐⭐⭐
**Use Google Colab**
```bash
!pip install -r requirements.txt
!bash run_all_steps.sh
!streamlit run app.py
```
- Total: 40-50 mins
- Free
- No setup needed
- GPU included

### Option 2: Professional Setup (1-2 hours)
**Use local GPU (NVIDIA RTX or better)**
```bash
pip install -r requirements.txt
bash run_all_steps.sh
streamlit run app.py
```
- Total: 45-60 mins
- Keep trained models locally
- Faster iteration for tweaks

### Option 3: Budget Setup (3 hours)
**Use local CPU**
```bash
pip install -r requirements.txt
bash run_all_steps.sh
streamlit run app.py
```
- Total: 2.5-3 hours
- No additional cost
- Good for learning

### Option 4: Ultra-Fast (25 mins)
**Skip training, use pretrained classifier**
```bash
# Run steps 1-7 only
pip install -r requirements.txt
python src/data/load_data.py
python src/data/merge_data.py
python src/embeddings/generate_embeddings.py
python src/retrieval/build_faiss.py
python src/evaluation/metrics.py
python src/reranking/cross_encoder.py
# Skip step 8 (training)
streamlit run app.py
```
- Total: 25-35 mins
- Use pretrained BERT
- Trade: Less customized classifier

---

## 💡 Speed Tips

### For CPU Users
❌ Don't bother optimizing Step 3/8
✅ Just use Google Colab free GPU instead

### For GPU Users
1. **Check CUDA availability**
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

2. **Increase batch sizes** (if GPU memory allows)
   - `generate_embeddings.py`: `batch_size=64` → `128`
   - `train_classifier.py`: `per_device_train_batch_size=16` → `32`

3. **Use Colab Pro** if training locally is slow
   - $10/month for P100/V100 GPU
   - Still faster than local CPU training

### For Everyone
1. **Run Steps 1-2 first** (quick)
2. **Run Step 3** while doing something else (15-20 mins)
3. **Run Steps 4-7** (fast)
4. **Run Step 8** overnight or on Colab (1-2 hours)

---

## 📱 Real-World Timing

### Scenario 1: You want results TODAY
```
1. Open Google Colab
2. Mount Drive
3. Install deps (5 mins)
4. Run run_all_steps.sh (45 mins)
5. Launch UI (instant)
= 50 MINS TOTAL ✅
```

### Scenario 2: You have a local GPU
```
1. Install deps (3 mins)
2. Run run_all_steps.sh (60 mins)
3. Launch UI (instant)
= 65 MINS TOTAL ✅
```

### Scenario 3: You only have CPU
```
1. Install deps (3 mins)
2. Run run_all_steps.sh (180 mins / 3 hours)
3. Launch UI (instant)
= 3+ HOURS (leave it running) ⏳
```

### Scenario 4: You want fastest possible
```
1. Open Colab Pro
2. Run run_all_steps.sh (40 mins)
3. Launch UI (instant)
= 40 MINS TOTAL ⚡
```

---

## ⚠️ Out of Memory Errors

If you get OOM during Step 3 or 8:

```bash
# Step 3: Reduce embedding batch size
# In src/embeddings/generate_embeddings.py
batch_size=64  →  batch_size=32  # or 16

# Step 8: Reduce training batch size
# In src/classification/train_classifier.py
per_device_train_batch_size=16  →  8
per_device_eval_batch_size=32  →  16
```

---

## 📊 Hardware Comparison

| Hardware | Step 3 (embed) | Step 8 (train) | Total | Cost |
|---|---|---|---|---|
| CPU (Intel i5) | 20 mins | 2 hours | 2.5 hrs | $0 |
| CPU (Intel i9) | 15 mins | 1.5 hrs | 2 hrs | $0 |
| GPU (RTX 3060) | 8 mins | 20 mins | 45 mins | $0 (one-time) |
| GPU (RTX 4090) | 5 mins | 12 mins | 30 mins | $0 (one-time) |
| **Colab Free** | 10 mins | 20 mins | 50 mins | **$0** |
| Colab Pro | 8 mins | 15 mins | 40 mins | $10/mo |

**Best value:** Google Colab Free (no setup, 50 mins)

---

## 🎯 My Recommendation

**Start with:** Google Colab (50 mins, free)
1. No installation
2. Free GPU
3. Results in under an hour
4. Can export to local machine

**Then:** Keep locally on GPU (if you have one)
1. For iteration/tweaking
2. Faster experimentation
3. Full privacy

---

## Summary

```
⏱️ Quick Version:      25-30 mins (skip training)
⚡ Standard Version:    45-60 mins (with training)
🎯 Colab Free:        40-50 mins (recommended!)
💻 Local CPU:         2.5-3 hours (not recommended)
🚀 Local GPU:         45-60 mins (if you have one)
```

**Recommendation: Use Google Colab** 
- Fastest: 40-50 mins
- Easiest: No setup
- Cheapest: Free!

Start now? 🚀
