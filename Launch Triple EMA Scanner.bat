@echo off
title Triple Weekly EMA Scanner - NSE
cd /d "%~dp0"

set "PY_EXE=C:\Users\Hello\AppData\Local\Programs\Python\Python313\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

netstat -ano | findstr ":8501 " | findstr "LISTENING" >nul 2>&1
if %errorlevel%==0 (
    echo Triple EMA Scanner is already running. Opening browser...
    start "" "http://localhost:8501"
    exit /b 0
)

echo Starting Triple Weekly EMA Scanner on http://localhost:8501 ...
echo (Keep this window open while using the app. Close it to stop the server.)
"%PY_EXE%" -m streamlit run "%~dp0app.py" --server.port 8501
if %errorlevel% neq 0 (
    echo.
    echo Failed to start Triple EMA Scanner. Press any key to close...
    pause >nul
)
