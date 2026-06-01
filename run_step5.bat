@echo off
echo ========================================
echo Step 5 - Test Retrieval
echo ========================================
cd /d %~dp0
python src/retrieval/retrieve.py
pause
