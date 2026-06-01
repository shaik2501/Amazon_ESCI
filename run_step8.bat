@echo off
echo ========================================
echo Step 8 - Train Classifier (1-2 hrs CPU)
echo ========================================
cd /d %~dp0
python src/classification/train_classifier.py
pause
