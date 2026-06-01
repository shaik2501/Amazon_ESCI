"""
🚀 ESCI Search System - Google Colab Quick Start
Copy this entire script into a Colab cell and click Run!

Time: 50-60 minutes (including upload)
GPU: Free T4 (automatically used)
Cost: $0
"""

import os
import sys
import subprocess
from google.colab import drive

print("\n" + "="*70)
print("🚀 ESCI SEARCH SYSTEM - GOOGLE COLAB SETUP")
print("="*70)

# ============================================================
# STEP 1: MOUNT GOOGLE DRIVE
# ============================================================
print("\n[1/5] 📱 Mounting Google Drive...")
print("      (Follow the popup to authorize)")

try:
    drive.mount('/content/drive', force_remount=True)
    print("      ✓ Drive mounted!")
except Exception as e:
    print(f"      ❌ Error mounting drive: {e}")
    sys.exit(1)

# ============================================================
# STEP 2: VERIFY PROJECT EXISTS
# ============================================================
print("\n[2/5] 📂 Checking for ESCI_Project folder...")

project_path = '/content/drive/MyDrive/ESCI_Project'

if not os.path.exists(project_path):
    print(f"\n      ❌ ERROR: Folder not found at {project_path}")
    print("\n      📋 What to do:")
    print("      1. Go to: https://drive.google.com")
    print("      2. Create folder: ESCI_Project")
    print("      3. Upload files from: e:\\ESCI_Project\\")
    print("      4. Come back and run this cell again")
    sys.exit(1)

os.chdir(project_path)
print(f"      ✓ Found! Working directory: {os.getcwd()}")

# Verify key files
required_files = [
    'requirements.txt',
    'app.py',
    'run_all_steps.sh',
    'src/data/load_data.py',
    'data/raw/shopping_queries_dataset_examples.parquet',
    'data/raw/shopping_queries_dataset_products.parquet'
]

print("\n      Checking files:")
missing = []
for file in required_files:
    path = os.path.join(project_path, file)
    if os.path.exists(path):
        size_mb = os.path.getsize(path) / (1024**2)
        size_str = f"{size_mb:.1f}MB" if size_mb > 1 else f"{size_mb*1024:.0f}KB"
        print(f"        ✓ {file} ({size_str})")
    else:
        print(f"        ✗ {file} MISSING")
        missing.append(file)

if missing:
    print(f"\n      ❌ Missing files: {missing}")
    print("      Please upload all files from e:\\ESCI_Project\\")
    sys.exit(1)

# ============================================================
# STEP 3: INSTALL DEPENDENCIES
# ============================================================
print("\n[3/5] 📦 Installing Python dependencies...")
print("      (This takes 3-5 minutes, please wait...)")

result = os.system('pip install -q -r requirements.txt 2>/dev/null')

if result == 0:
    print("      ✓ Dependencies installed!")
else:
    print("      ⚠ Some dependencies may have failed, continuing anyway...")

# ============================================================
# STEP 4: RUN PIPELINE
# ============================================================
print("\n[4/5] 🚀 Running ESCI Pipeline...")
print("\n      ⏱ Estimated time: 40-50 minutes")
print("      📊 Steps:")
print("         1. Load & inspect data (1 min)")
print("         2. Merge dataset (3 mins)")
print("         3. Generate embeddings (8-10 mins) ← longest")
print("         4. Build FAISS index (2-3 mins)")
print("         5. Test retrieval (1 min)")
print("         6. Evaluate metrics (2-3 mins)")
print("         7. Test reranking (2-3 mins)")
print("         8. Train classifier (15-20 mins) ← second longest")
print("         9. Test classifier (1 min)")
print("         10. Prepare for Streamlit (instant)")
print("\n      ⏳ Starting pipeline...\n")

result = os.system('bash run_all_steps.sh')

# ============================================================
# STEP 5: COMPLETION MESSAGE
# ============================================================
print("\n" + "="*70)

if result == 0:
    print("✓ PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\n🎉 What's ready:")
    print("   • Merged dataset: data/processed/merged_dataset.parquet")
    print("   • Embeddings: data/embeddings/product_embeddings.npy")
    print("   • FAISS index: models/faiss_index.bin")
    print("   • Classifier: models/esci_classifier/")
    print("\n🚀 Next step: Launch Streamlit UI")
    print("="*70)
    print("\nCopy this into a new cell and run:")
    print("\n" + "─"*70)
    print("""
# Launch Streamlit UI
import subprocess
import time

subprocess.Popen(['streamlit', 'run', 'app.py', '--server.headless', 'true'])
time.sleep(3)

print("\\n" + "="*60)
print("✓ Streamlit is running!")
print("="*60)
print("\\nLocalhost URL: http://localhost:8501")
print("\\nTip: To make it public, use ngrok or Streamlit Cloud")
print("="*60)
""")
    print("─"*70)

else:
    print("❌ PIPELINE FAILED")
    print("="*70)
    print("\n⚠ Check the error messages above.")
    print("\nCommon issues:")
    print("  • Out of memory: Reduce batch sizes in code")
    print("  • GPU not available: Runtime → Change runtime type → GPU")
    print("  • File not found: Verify all files are uploaded")
    print("  • Network error: Try mounting Drive again")

print("\n" + "="*70)
print("📚 Documentation:")
print("="*70)
print("  • Full guide: RUN_IN_COLAB.md")
print("  • Troubleshooting: README.md")
print("  • Time estimates: TIME_ESTIMATION.md")
print("  • Hybrid approach: HYBRID_APPROACH.md")
print("="*70 + "\n")
