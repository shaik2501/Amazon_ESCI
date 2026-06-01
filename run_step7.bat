@echo off
echo ========================================
echo Step 7 - Test Reranking
echo ========================================
cd /d %~dp0
python src/reranking/cross_encoder.py
pause
