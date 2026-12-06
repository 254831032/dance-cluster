@echo off
chcp 65001 >nul
cd /d "%~dp0"
"E:\dance-native\.venv\Scripts\pythonw.exe" app.py
