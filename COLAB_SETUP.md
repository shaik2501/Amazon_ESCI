# 🚀 Google Colab Setup Guide

This guide helps you run the ESCI Search System on Google Colab for free GPU acceleration.

## ⚡ Why Google Colab?

- **Free GPU**: 12GB GPU memory (vs CPU-only on your machine)
- **Faster Training**: Classifier trains in 20-30 mins (vs 1-2 hours on CPU)
- **Faster Embeddings**: 5-10 mins (vs 15-20 mins on CPU)
- **No Setup**: Just open a browser

## 📋 Pre-requisites

1. Google account (free)
2. Google Drive account (free, 15GB storage)
3. This ESCI_Project folder uploaded to Drive

## 🔗 Step 1: Upload Project to Google Drive

### Option A: Via Web Browser
1. Go to https://drive.google.com
2. Create folder `ESCI_Project`
3. Upload all files from `e:\ESCI_Project\`:
   - `data/raw/*.parquet`
   - `src/` folder
   - `requirements.txt`
   - `app.py`
   - etc.

### Option B: Via Desktop Sync
1. Install Google Drive for Desktop
2. Sync `e:\ESCI_Project\` with Drive

## 💻 Step 2: Open Google Colab

Go to https://colab.research.google.com

## 📝 Step 3: Create Colab Notebook

In Colab, create new cell and run:

```python
# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Navigate to project
%cd /content/drive/MyDrive/ESCI_Project

# Verify structure
!ls -la
!ls data/raw/
```

## 📦 Step 4: Install Dependencies

```bash
!pip install -r requirements.txt --quiet
```

Takes ~3-5 minutes first time.

## 🚀 Step 5: Run All Steps

### Option A: Run All at Once
```bash
!bash run_all_steps.sh
```

Takes ~30-45 minutes total on GPU:
- Step 1-2: ~5 mins
- Step 3 (embeddings): ~8 mins (vs 15-20 on CPU)
- Step 4 (FAISS): ~2 mins
- Step 5-7: ~5 mins
- Step 8 (training): ~15 mins (vs 1-2 hours on CPU!)
- Step 9-10: ~3 mins

### Option B: Run Step-by-Step

```python
# Step 1: Load data
!python src/data/load_data.py

# Step 2: Merge
!python src/data/merge_data.py

# Step 3: Embeddings (takes time, grab coffee ☕)
!python src/embeddings/generate_embeddings.py

# Step 4: FAISS
!python src/retrieval/build_faiss.py

# Step 5: Test retrieval
!python src/retrieval/retrieve.py

# Step 6: Evaluate
!python src/evaluation/metrics.py

# Step 7: Reranking
!python src/reranking/cross_encoder.py

# Step 8: Train classifier (10-15 mins on GPU)
!python src/classification/train_classifier.py

# Step 9: Test classifier
!python src/classification/predict.py
```

## 🎨 Step 6: Launch Streamlit

```bash
# Install streamlit-tunnel for Colab support
!pip install streamlit-tunnel --quiet

# Run app with tunnel
!streamlit run app.py &
```

Or use simpler approach:

```python
import subprocess
import time

# Start Streamlit in background
subprocess.Popen(['streamlit', 'run', 'app.py', '--server.headless', 'true'])
time.sleep(3)

# Print connection info
!echo "Access at http://localhost:8501"
```

Then use **ngrok tunnel** or **Cloudflare tunnel** to expose:

```bash
!pip install streamlit-tunnel --quiet
!streamlit run app.py &
```

## 🔧 Advanced: Full Colab Script

Copy this complete script into a Colab cell:

```python
# ============================================
# ESCI Search System - Complete Colab Setup
# ============================================

import os
import sys
from google.colab import drive

# Mount Drive
print("Mounting Google Drive...")
drive.mount('/content/drive', force_remount=True)
os.chdir('/content/drive/MyDrive/ESCI_Project')

# Install dependencies
print("\n" + "="*60)
print("Installing dependencies...")
print("="*60)
os.system('pip install -r requirements.txt --quiet')

# Run all steps
print("\n" + "="*60)
print("ESCI Search System - Full Pipeline")
print("="*60)

steps = [
    ('Step 1: Load Data', 'python src/data/load_data.py'),
    ('Step 2: Merge Dataset', 'python src/data/merge_data.py'),
    ('Step 3: Embeddings (8 mins)', 'python src/embeddings/generate_embeddings.py'),
    ('Step 4: FAISS Index', 'python src/retrieval/build_faiss.py'),
    ('Step 5: Test Retrieval', 'python src/retrieval/retrieve.py'),
    ('Step 6: Evaluate Metrics', 'python src/evaluation/metrics.py'),
    ('Step 7: Test Reranking', 'python src/reranking/cross_encoder.py'),
    ('Step 8: Train Classifier (15 mins on GPU)', 'python src/classification/train_classifier.py'),
    ('Step 9: Test Classifier', 'python src/classification/predict.py'),
]

for step_name, command in steps:
    print(f"\n▶️  {step_name}...")
    exit_code = os.system(command)
    if exit_code != 0:
        print(f"❌ {step_name} failed!")
        break
    print(f"✓ {step_name} completed")

print("\n" + "="*60)
print("✓ All steps completed!")
print("="*60)
print("\nNext: Launch Streamlit UI")
print("!streamlit run app.py")
```

## 🌐 Streamlit on Colab (Advanced)

### Option 1: Using streamlit-cloud (Recommended)

Deploy for free on Streamlit Cloud:

1. Push code to GitHub
2. Go to https://share.streamlit.io
3. Deploy from repo
4. URL: `https://[username]-esci-search.streamlit.app`

### Option 2: Using Localtunnel

```bash
!pip install localtunnel --quiet
!streamlit run app.py --server.port 8501 &
!npx localtunnel --port 8501
```

### Option 3: Using Cloudflare Tunnel

```bash
!pip install pyngrok --quiet
from pyngrok import ngrok
ngrok.set_auth_token("YOUR_NGROK_TOKEN")  # Free from https://ngrok.com

public_url = ngrok.connect(8501)
!streamlit run app.py
```

## 📊 GPU Acceleration Tips

Check GPU available:
```python
!nvidia-smi
```

If GPU available:
- Embedding generation: ~8 mins (vs 15-20 CPU)
- Classifier training: ~15 mins (vs 1-2 hours CPU)

If GPU not available:
1. Runtime → Change runtime type → GPU (Tesla T4)
2. Restart and re-run

## 🐛 Troubleshooting on Colab

**Problem:** "No space left on device"
**Fix:** Colab has 70GB storage. If full:
```bash
!rm -rf ~/.cache/  # Clear cache
!rm -rf /root/.cache/  # Clear model cache
```

**Problem:** "CUDA out of memory"
**Fix:** Reduce batch size:
- In `generate_embeddings.py`: change `batch_size=64` → `batch_size=32`
- In `train_classifier.py`: change `per_device_train_batch_size=16` → `8`

**Problem:** "Can't access Drive files"
**Fix:** 
```bash
!ls /content/drive/MyDrive/ESCI_Project/data/raw/
# If empty, re-upload files
```

**Problem:** "Models not found after reboot"
**Fix:** Colab disconnects. Re-mount and re-run:
```python
drive.mount('/content/drive', force_remount=True)
os.chdir('/content/drive/MyDrive/ESCI_Project')
!python src/classification/predict.py
```

## 💾 Download Results

After training, download results:

```python
from google.colab import files
import shutil

# Zip models and data
shutil.make_archive('esci_results', 'zip', '/content/drive/MyDrive/ESCI_Project/models')

# Download
files.download('esci_results.zip')
```

## 📈 Performance Comparison

| Task | CPU (Local) | Colab GPU |
|---|---|---|
| Embeddings | 15-20 mins | 8 mins |
| FAISS Index | 2-3 mins | 1 min |
| Classifier Train | 1-2 hours | 15 mins |
| **Total** | **~2.5 hours** | **~40 mins** |

## 🎯 Next Steps

1. ✓ Upload project to Drive
2. ✓ Mount Drive in Colab
3. ✓ Install dependencies
4. ✓ Run all steps
5. ✓ Launch Streamlit
6. ? Deploy to Streamlit Cloud (optional)

---

**Need help?** Check `/content/drive/MyDrive/ESCI_Project/README.md`
