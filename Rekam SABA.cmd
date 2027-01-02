@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" monitor_video.py --rekam-saba
if errorlevel 1 pause
