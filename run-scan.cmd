@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === CryptoRadar 单次盯盘扫描（含 AI 解读）===
.venv\Scripts\python.exe radar.py %*
echo.
pause