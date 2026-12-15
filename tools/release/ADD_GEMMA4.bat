@echo off
rem Downloads Gemma 4 E2B (3.5 GB) straight onto the PocketAI USB. Asks for YES first. Needs internet.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0add_model.ps1" -Gemma
echo.
pause
