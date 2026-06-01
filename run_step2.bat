@echo off
echo ========================================
echo Step 2 - Merge Dataset
echo ========================================
cd /d %~dp0
python src/data/merge_data.py
pause
