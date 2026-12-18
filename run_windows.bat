@echo off
cd /d "%~dp0"
py -3.12 -m venv .venv || goto end
call .venv\Scripts\activate
pip install -r requirements.txt || goto end
if not exist .streamlit\secrets.toml copy .streamlit\secrets.toml.example .streamlit\secrets.toml & notepad .streamlit\secrets.toml
python check.py
streamlit run app.py
:end
pause
