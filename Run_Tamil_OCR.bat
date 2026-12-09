@echo off
cd /d "%~dp0"
echo Starting Tamil OCR for all screenshots in this folder...
node tamil_ocr.mjs
echo.
pause
