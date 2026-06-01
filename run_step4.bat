@echo off
echo ========================================
echo Step 4 - Build FAISS Index (2-3 mins)
echo ========================================
cd /d %~dp0
python src/retrieval/build_faiss.py
pause
