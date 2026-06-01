@echo off
echo ========================================
echo Step 9 - Test Classifier
echo ========================================
cd /d %~dp0
python src/classification/predict.py
pause
