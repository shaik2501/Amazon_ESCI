@echo off
echo ========================================
echo Step 3 - Generate Embeddings (15-20 mins)
echo ========================================
cd /d %~dp0
python src/embeddings/generate_embeddings.py
pause
