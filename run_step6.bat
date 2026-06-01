@echo off
echo ========================================
echo Step 6 - Evaluate Retrieval
echo ========================================
cd /d %~dp0
python src/evaluation/metrics.py
pause
