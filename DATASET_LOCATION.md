# 📦 Dataset Location Guide for Google Colab

**Where are your dataset files?**
**Where should they go in Colab?**

---

## 📍 CURRENT LOCATION (Local Machine)

Your dataset files are already here:
```
e:\ESCI_Project\data\raw\
├── shopping_queries_dataset_examples.parquet    (50 MB)
├── shopping_queries_dataset_products.parquet    (1.03 GB)
└── shopping_queries_dataset_sources.csv         (small)
```

**Total size: ~1.08 GB**

---

## ✅ GOOGLE DRIVE STRUCTURE (What You Need)

### Required Folder Structure

```
Google Drive (My Drive)
└── ESCI_Project/
    ├── src/                          ← All Python code
    ├── data/
    │   └── raw/
    │       ├── shopping_queries_dataset_examples.parquet      ✓
    │       ├── shopping_queries_dataset_products.parquet      ✓
    │       └── shopping_queries_dataset_sources.csv           ✓
    ├── requirements.txt
    ├── app.py
    ├── run_all_steps.sh
    └── ... (other files)
```

---

## 🚀 HOW TO UPLOAD DATASET

### OPTION A: Easiest (Drag & Drop All at Once)

**Step 1: In File Explorer (Windows)**
```
Open: e:\ESCI_Project\
```

**Step 2: Google Drive (in Browser)**
```
1. Go to: https://drive.google.com
2. Create folder: ESCI_Project
3. Open ESCI_Project folder
4. Drag & drop entire folder: e:\ESCI_Project\
   (This uploads everything including data/raw/)
```

**Result:**
```
Google Drive/ESCI_Project/
├── data/raw/
│   ├── shopping_queries_dataset_examples.parquet ✓
│   ├── shopping_queries_dataset_products.parquet ✓
│   └── shopping_queries_dataset_sources.csv ✓
├── src/
├── app.py
└── ... all files
```

**Time: 10 minutes**

---

### OPTION B: Manual Upload (If Drag & Drop Doesn't Work)

**Step 1: Open Google Drive**
```
https://drive.google.com
```

**Step 2: Create Folder Structure**
```
1. Create: ESCI_Project (top level)
2. Open it
3. Create: data folder
4. Open data
5. Create: raw folder
6. Open raw
```

**Step 3: Upload Dataset Files**
```
1. In Google Drive (in raw folder), click "New" → "File upload"
2. Select from: e:\ESCI_Project\data\raw\
3. Select files:
   • shopping_queries_dataset_examples.parquet
   • shopping_queries_dataset_products.parquet
   • shopping_queries_dataset_sources.csv
4. Upload
```

**Result: Same structure** ✓

**Time: 15 minutes (slower but works)**

---

### OPTION C: Selective Upload (If Space Issues)

**Minimum files needed:**
```
REQUIRED:
✓ shopping_queries_dataset_examples.parquet      (must have)
✓ shopping_queries_dataset_products.parquet      (must have)

OPTIONAL:
• shopping_queries_dataset_sources.csv           (not used)
```

**If you only upload required files:**
- Still ~1.05 GB
- Everything still works
- Just skip the .csv file

---

## ✅ VERIFY CORRECT STRUCTURE

**In Google Drive, you should see:**

```
ESCI_Project/
├── data/
│   ├── raw/
│   │   └── shopping_queries_dataset_examples.parquet
│   │   └── shopping_queries_dataset_products.parquet
│   │   └── shopping_queries_dataset_sources.csv (optional)
│   ├── processed/    (created during pipeline)
│   └── embeddings/   (created during pipeline)
├── src/
│   ├── data/
│   ├── embeddings/
│   ├── retrieval/
│   ├── reranking/
│   ├── classification/
│   └── evaluation/
├── models/           (created during pipeline)
├── app.py
├── requirements.txt
├── run_all_steps.sh
└── ... other files
```

---

## 🎯 QUICK CHECKLIST

Before running in Colab:

- [ ] Google Drive: ESCI_Project folder created
- [ ] Google Drive: data/raw/ folder created
- [ ] Google Drive: All 3 parquet files uploaded to data/raw/
- [ ] Google Drive: src/ folder uploaded
- [ ] Google Drive: app.py uploaded
- [ ] Google Drive: requirements.txt uploaded
- [ ] Google Drive: run_all_steps.sh uploaded
- [ ] Total uploaded: ~1-2 GB

---

## 🔍 WHERE PYTHON CODE LOOKS FOR DATA

When you run in Colab, the code automatically finds files here:

```python
# In Python (Colab):
examples = pd.read_parquet('data/raw/shopping_queries_dataset_examples.parquet')
products = pd.read_parquet('data/raw/shopping_queries_dataset_products.parquet')
```

**It expects:**
```
/content/drive/MyDrive/ESCI_Project/
├── data/raw/shopping_queries_dataset_examples.parquet
└── data/raw/shopping_queries_dataset_products.parquet
```

**The code already handles this** ✅

---

## ⚠️ COMMON MISTAKES

### ❌ WRONG: Uploading files to wrong location
```
ESCI_Project/
├── shopping_queries_dataset_examples.parquet  ✗ WRONG!
```

### ✅ CORRECT: In data/raw/ subfolder
```
ESCI_Project/
└── data/raw/
    ├── shopping_queries_dataset_examples.parquet  ✓ RIGHT!
```

---

### ❌ WRONG: Missing the data folder
```
ESCI_Project/
├── raw/
│   └── shopping_queries_dataset_examples.parquet  ✗ WRONG!
```

### ✅ CORRECT: data/raw/ structure
```
ESCI_Project/
└── data/raw/
    └── shopping_queries_dataset_examples.parquet  ✓ RIGHT!
```

---

## 📊 FILE SIZES

What you're uploading:

```
shopping_queries_dataset_examples.parquet    50 MB
shopping_queries_dataset_products.parquet    1.03 GB
shopping_queries_dataset_sources.csv         small
────────────────────────────────────────────
TOTAL:                                       ~1.08 GB

Google Drive free storage:                   15 GB
Your space after upload:                     ~14 GB left ✓
```

**Plenty of space!** ✓

---

## 🚀 STEP BY STEP (Simplest Method)

### Step 1: Open File Explorer
```
C:\Users\Awaiz\Downloads\
or
e:\ESCI_Project\
```

### Step 2: Google Drive
```
https://drive.google.com
```

### Step 3: Create Folder
```
Click "New" → "Folder" → Name: ESCI_Project
```

### Step 4: Open Folder
```
Double-click ESCI_Project
```

### Step 5: Upload Everything
```
Drag e:\ESCI_Project\ into the browser
Drop it here
Wait ~10 minutes
```

### Step 6: Verify
```
Open ESCI_Project
You should see:
├── data/ (with raw/ subfolder containing .parquet files)
├── src/
├── app.py
├── requirements.txt
└── ...
```

### Step 7: Colab
```
Open: https://colab.research.google.com
Paste: COLAB_QUICK_START.py
Click: Play ▶
```

---

## 💡 Pro Tip

When uploading large files (1GB+):
```
✓ Use wired internet (faster, more stable)
✓ Upload during off-peak hours
✓ Keep browser tab open during upload
✓ Drag & drop (faster than file upload dialog)
✓ Allow 10-15 minutes for 1GB
```

---

## ✅ SUMMARY

**Your dataset is HERE:**
```
e:\ESCI_Project\data\raw\
├── shopping_queries_dataset_examples.parquet
├── shopping_queries_dataset_products.parquet
└── shopping_queries_dataset_sources.csv
```

**It should be THERE in Google Drive:**
```
ESCI_Project/data/raw/
├── shopping_queries_dataset_examples.parquet
├── shopping_queries_dataset_products.parquet
└── shopping_queries_dataset_sources.csv
```

**Just drag e:\ESCI_Project\ to Google Drive** ✓

**Everything handles itself from there!** ✓

---

## 🎯 When Running in Colab

The COLAB_QUICK_START.py script automatically:
- ✓ Mounts Google Drive
- ✓ Finds the data in correct location
- ✓ Loads the parquet files
- ✓ Creates processed/ folder automatically
- ✓ Creates embeddings/ folder automatically
- ✓ No manual setup needed!

Just upload the files and let it run! 🚀

---

**Ready?**

1. Drag `e:\ESCI_Project\` to Google Drive
2. Wait 10 minutes
3. Open Colab
4. Paste code
5. Click Play ▶

**That's it!** ✨
