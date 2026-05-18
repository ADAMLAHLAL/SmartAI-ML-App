@echo off
cd /d "%~dp0"
IF NOT EXIST venv (
    echo Creation de l'environnement virtuel...
    python -m venv venv
)
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
pause
