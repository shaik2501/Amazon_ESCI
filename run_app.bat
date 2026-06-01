@echo off
echo ========================================
echo Launching Streamlit UI
echo ========================================
cd /d %~dp0
streamlit run app.py
