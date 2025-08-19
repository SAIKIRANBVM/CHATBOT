@echo off
echo Starting Backend Server...
cd /d "%~dp0"
call venv\Scripts\activate
cd backend
python -m uvicorn api:app --reload --host 0.0.0.0 --port 8000
pause
