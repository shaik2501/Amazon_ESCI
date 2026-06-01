@echo off
echo ========================================
echo Step 1 - Load and Inspect Data
echo ========================================
cd /d %~dp0
python src/data/load_data.py
pause
