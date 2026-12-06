@echo off
chcp 65001 >nul
cd /d "%~dp0"
"E:\dance-native\.venv\Scripts\python.exe" 批量生成预览.py
pause
