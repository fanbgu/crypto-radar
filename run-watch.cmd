@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === CryptoRadar 循环盯盘（Ctrl+C 停止）===
.venv\Scripts\python.exe radar.py --watch %*
pause