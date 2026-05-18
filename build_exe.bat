@echo off
cd /d "%~dp0"
IF NOT EXIST venv (
    echo Creation de l'environnement virtuel...
    python -m venv venv
)
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
if exist SmartAI_ML_App.spec del SmartAI_ML_App.spec
pyinstaller --noconfirm --clean --onefile --windowed --name SmartAI_ML_App --icon=assets\icon.ico --add-data "assets;assets" --add-data "config.json;." main.py

echo.
echo Si tout est correct, le fichier EXE est ici : dist\SmartAI_ML_App.exe
echo.
pause
