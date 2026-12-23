@echo off
cd /d "C:\Users\Hello\Desktop\Triple EMA Scanner"
python run_telegram_check.py --force-refresh
if errorlevel 1 (
    echo.
    echo [ERROR] Please save your Telegram Bot Token and Chat ID in Tab 5 first.
    pause
)
