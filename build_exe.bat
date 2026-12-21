@echo off
REM Build a standalone exe (output: dist\MangaTranslator\MangaTranslator.exe)
cd /d %~dp0
echo [1/2] Installing required packages...
python -m pip install -r requirements.txt pyinstaller
if errorlevel 1 goto fail
echo [2/2] Building exe...
python -m PyInstaller --noconfirm --clean --windowed --name MangaTranslator gui.py
if errorlevel 1 goto fail
xcopy fonts dist\MangaTranslator\fonts\ /E /I /Y >nul
echo.
echo DONE: dist\MangaTranslator\MangaTranslator.exe
pause
exit /b 0
:fail
echo.
echo BUILD FAILED - see the messages above.
pause
