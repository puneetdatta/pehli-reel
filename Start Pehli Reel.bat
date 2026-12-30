@echo off
cd /d "%~dp0"
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8765"
"%USERPROFILE%\pehli-reel-env\Scripts\python.exe" -B server.py
pause
