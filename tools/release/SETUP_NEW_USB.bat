@echo off
rem A-to-Z for a new or wrongly formatted USB stick. ERASES the stick you choose (asks you to type ERASE).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_new_usb.ps1"
echo.
pause
