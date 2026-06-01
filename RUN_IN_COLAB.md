# 🚀 How to Run in Google Colab from Your Local Machine

**Complete step-by-step guide — No coding required!**

---

## 📋 Prerequisites

1. Google Account (free)
2. Google Drive (free, 15GB storage)
3. Your ESCI_Project folder on local machine ✅ (already have it!)

---

## 🎯 OPTION A: Easiest (Upload Folder to Drive)

### Step 1: Open Google Drive
Go to: https://drive.google.com

### Step 2: Create Folder
1. Click **"New"** (top left)
2. Click **"Folder"**
3. Name it: `ESCI_Project`
4. Click **"Create"**

### Step 3: Upload Project Folder
1. Open the new `ESCI_Project` folder
2. Click **"New"** → **"File upload"** OR drag & drop
3. Upload ALL files from `e:\ESCI_Project\`:
   - `src/` folder
   - `data/raw/` (with parquet files)
   - `requirements.txt`
   - `app.py`
   - `.gitignore`
   - `README.md`
   - etc.

**Or use folder upload:**
1. Right-click in Drive
2. Upload folder → Select `e:\ESCI_Project`

⏱️ Takes 5-10 minutes (dataset files are ~1GB)

### Step 4: Open Google Colab
Go to: https://colab.research.google.com

### Step 5: Create New Notebook
1. Click **"File"** → **"New Notebook"**
2. Rename: `ESCI_Pipeline` (top left)

### Step 6: Mount Drive & Run Pipeline

Copy this code into the first cell:

```python
# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Navigate to project
import os
os.chdir('/content/drive/MyDrive/ESCI_Project')

# Verify structure
print("✓ Project files:")
os.system('ls -la')
print("\n✓ Dataset files:")
os.system('ls -la data/raw/')
```

**Click Run** (play button) → Wait for Drive mount popup → Click "Allow"

### Step 7: Install Dependencies

In a new cell, paste:

```python
# Install required packages
!pip install -r requirements.txt --quiet
print("✓ Dependencies installed!")
```

**Click Run** → Wait 3-5 minutes

### Step 8: Run All Steps

In a new cell, paste:

```python
# Run complete pipeline
!bash run_all_steps.sh
```

**Click Run** → Wait 40-50 minutes ☕

### Step 9: Launch Streamlit

In a new cell, paste:

```python
# Start Streamlit
import subprocess
import time

# Start in background
subprocess.Popen(['streamlit', 'run', 'app.py', '--server.headless', 'true'])
time.sleep(3)

# Print connection info
print("\n" + "="*60)
print("✓ Streamlit is running!")
print("="*60)
print("\nAccess via ngrok tunnel:")
print("(See cell output for URL)")
```

**Click Run** → Streamlit starts

---

## 🎯 OPTION B: Faster (Use Pre-made Colab Notebook)

I'll create a ready-to-use Colab notebook:

### Step 1: Open Colab
https://colab.research.google.com

### Step 2: Paste This Complete Script

Create new notebook and paste entire code:

```python
# ============================================================
# ESCI Search System - Complete Colab Pipeline
# ============================================================

import os
import sys
from google.colab import drive
import subprocess

print("="*60)
print("ESCI SEARCH SYSTEM - GOOGLE COLAB SETUP")
print("="*60)

# Step 1: Mount Drive
print("\n[1/6] Mounting Google Drive...")
drive.mount('/content/drive', force_remount=True)

# Step 2: Navigate to project
project_path = '/content/drive/MyDrive/ESCI_Project'
if not os.path.exists(project_path):
    print(f"\n❌ ERROR: {project_path} not found!")
    print("Please upload ESCI_Project folder to Google Drive first.")
    sys.exit(1)

os.chdir(project_path)
print(f"✓ Working directory: {os.getcwd()}")

# Step 3: Install dependencies
print("\n[2/6] Installing dependencies...")
os.system('pip install -r requirements.txt --quiet 2>/dev/null')
print("✓ Dependencies installed!")

# Step 4: Run pipeline
print("\n[3/6] Running ESCI Pipeline (40-50 mins)...")
print("\nSteps:")
print("  1. Load & inspect data")
print("  2. Merge dataset")
print("  3. Generate embeddings (8-10 mins)")
print("  4. Build FAISS index")
print("  5. Test retrieval")
print("  6. Evaluate metrics")
print("  7. Test reranking")
print("  8. Train classifier (15-20 mins)")
print("  9. Test classifier")
print("  10. Ready for Streamlit\n")

exit_code = os.system('bash run_all_steps.sh')

if exit_code == 0:
    print("\n" + "="*60)
    print("✓ PIPELINE COMPLETE!")
    print("="*60)
    print("\nNext: Launch Streamlit UI")
    print("  !streamlit run app.py")
else:
    print("\n❌ Pipeline failed. Check output above.")

# Summary
print("\n" + "="*60)
print("NEXT STEPS:")
print("="*60)
print("""
1. Copy the cell below
2. Paste in new cell
3. Click Run to launch Streamlit

CODE FOR NEXT CELL:
─────────────────────
import subprocess
import time

subprocess.Popen(['streamlit', 'run', 'app.py', '--server.headless', 'true'])
time.sleep(3)
print("Streamlit is running at http://localhost:8501")
─────────────────────
""")
```

**Click Run** → Automatic setup complete!

---

## 🎯 OPTION C: Docker Container (Advanced)

If you prefer container-based setup:

```bash
# Local machine: Create Dockerfile in E:\ESCI_Project\

cat > Dockerfile << EOF
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt --quiet

COPY . .

CMD ["bash", "run_all_steps.sh"]
EOF

# Build and run
docker build -t esci-search .
docker run -v "$(pwd)/data:/app/data" esci-search
```

**But easier to just use Colab!**

---

## 📱 Step-by-Step Screenshots

### 1️⃣ Create Folder in Drive
```
Google Drive → New → Folder → "ESCI_Project"
```

### 2️⃣ Upload Files
```
Open ESCI_Project → New → Folder upload → Select e:\ESCI_Project
```

### 3️⃣ Open Colab
```
colab.research.google.com → File → New Notebook
```

### 4️⃣ Mount & Install
```python
from google.colab import drive
drive.mount('/content/drive')
os.chdir('/content/drive/MyDrive/ESCI_Project')
!pip install -r requirements.txt
```

### 5️⃣ Run Pipeline
```python
!bash run_all_steps.sh
```

### 6️⃣ Launch UI
```python
!streamlit run app.py
```

---

## ⚠️ Common Issues & Solutions

### "ESCI_Project not found"
**Solution:**
1. Check folder is in: `Google Drive → My Drive → ESCI_Project`
2. Make sure you uploaded files (not just folder)
3. Verify parquet files are in: `ESCI_Project → data → raw`

### "Out of memory"
**Solution:**
```python
# Reduce batch sizes before running pipeline

# Edit src/embeddings/generate_embeddings.py
# Change: batch_size=64 to batch_size=32

# Edit src/classification/train_classifier.py  
# Change: per_device_train_batch_size=16 to 8
```

### "Can't import modules"
**Solution:**
```python
import sys
sys.path.append('/content/drive/MyDrive/ESCI_Project/src')
```

### "Streamlit won't start"
**Solution:**
```python
# Simple approach - just run steps without UI
!python src/classification/predict.py

# For UI, use ngrok tunnel:
!pip install pyngrok
from pyngrok import ngrok
public_url = ngrok.connect(8501)
!streamlit run app.py
```

### "GPU not available"
**Solution:**
1. Click **Runtime** (top menu)
2. Click **Change runtime type**
3. Select **GPU** (T4)
4. Click **Save**
5. Re-run cells

---

## 🎁 Download Results Back to Local

After training completes:

```python
# Download trained models
from google.colab import files
import shutil

# Zip the models
shutil.make_archive('/tmp/esci_models', 'zip', '/content/drive/MyDrive/ESCI_Project/models')

# Download
files.download('/tmp/esci_models.zip')

# Download merged dataset
shutil.make_archive('/tmp/esci_data', 'zip', '/content/drive/MyDrive/ESCI_Project/data/processed')
files.download('/tmp/esci_data.zip')
```

Then extract locally and you have everything!

---

## 🔄 Workflow: Local + Colab

### Best Practice:
1. **Local**: Edit code, test scripts
2. **Colab**: Run expensive computations (embedding, training)
3. **Local**: Download results, use the trained models
4. **Colab**: Deploy Streamlit UI for sharing

```
Local Machine (Development)
        ↓
    Code Changes
        ↓
Google Colab (GPU Training)
        ↓
    Trained Models
        ↓
Local Machine (Results) or Colab (Deploy)
```

---

## ✅ Quick Checklist

- [ ] Google Drive folder created: `ESCI_Project`
- [ ] Files uploaded (1.08 GB total)
- [ ] Google Colab notebook created
- [ ] Dependencies installed
- [ ] Pipeline runs successfully (40-50 mins)
- [ ] Results downloaded (optional)
- [ ] Streamlit UI works

---

## 📊 Timeline for Colab

```
Setup:        5 minutes
Upload:       10 minutes (depends on internet)
Mount Drive:  1 minute
Install Deps: 3 minutes
Run Pipeline: 40-50 minutes
─────────────────────────
TOTAL:        60-70 minutes

Or if files already uploaded:
→ Just 45 minutes!
```

---

## 🎯 Recommended Setup

### For First Run (Fastest):
1. Upload project to Drive (10 mins)
2. Create Colab notebook
3. Paste Option B script
4. Click Run (50 mins)
5. Download results

### For Development:
1. Edit code locally
2. Upload to Drive
3. Re-run in Colab
4. Download results
5. Iterate

### For Production:
1. Run in Colab
2. Deploy Streamlit (with ngrok)
3. Share URL with others
4. Keep running 24/7

---

## 🚀 Start Now!

### Super Quick:
1. Go to https://drive.google.com
2. Upload `e:\ESCI_Project`
3. Go to https://colab.research.google.com
4. Paste Option B code
5. Click Run

**Done in 60 minutes with free GPU!** ✨

---

## 💬 Need Help?

If anything fails:
1. Check error message
2. Look at "Common Issues" section above
3. Try restarting runtime (Runtime → Restart runtime)
4. Make sure GPU is enabled
5. Check internet connection (for Drive mount)

---

**Ready? Open Google Colab now!** 🚀

https://colab.research.google.com
