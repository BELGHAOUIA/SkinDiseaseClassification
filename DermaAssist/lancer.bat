@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv (
  echo Premiere installation : creation de l'environnement Python...
  python -m venv .venv || (echo Python introuvable : installez Python 3.11 depuis python.org & pause & exit /b)
  call .venv\Scripts\activate.bat
  python -m pip install --upgrade pip
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate.bat
)
python app\server.py %*
pause
