@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === CryptoRadar 信号回测（1h x 1000根）===
.venv\Scripts\python.exe radar.py --backtest %*
echo.
pause