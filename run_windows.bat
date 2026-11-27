@echo off
cd /d "%~dp0"
echo Setting up SatisAI Python environment...
if not exist .venv python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Starting SatisAI dashboard at http://localhost:8501
python -m streamlit run app.py
pause
