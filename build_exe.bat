@echo off
REM Build standalone exe (dist\ImageTranslator\ImageTranslator.exe) and installer if Inno Setup 6 is installed
cd /d %~dp0
for /f "delims=" %%v in ('python -c "import version; print(version.APP_VERSION)"') do set APP_VER=%%v
if "%APP_VER%"=="" set APP_VER=0.1.0

echo [1/3] Installing required packages (with DirectML GPU support)...
python -m pip uninstall -y onnxruntime >nul 2>nul
python -m pip install -r requirements-gpu.txt pyinstaller
if errorlevel 1 goto fail

echo [2/3] Building ImageTranslator v%APP_VER% exe...
python -m PyInstaller --noconfirm --clean --windowed --collect-binaries onnxruntime --name ImageTranslator gui.py
if errorlevel 1 goto fail
xcopy fonts dist\ImageTranslator\fonts\ /E /I /Y >nul

echo [3/3] Building Windows installer (optional)...
set ISCC=C:\Program Files (x86)\Inno Setup 6\ISCC.exe
if exist "%ISCC%" (
  "%ISCC%" "/DAppVersion=%APP_VER%" installer\ImageTranslator.iss
  if errorlevel 1 goto fail
  echo.
  echo DONE: dist\release\ImageTranslator-Setup-v%APP_VER%.exe
) else (
  where iscc >nul 2>nul
  if not errorlevel 1 (
    iscc "/DAppVersion=%APP_VER%" installer\ImageTranslator.iss
    if errorlevel 1 goto fail
    echo.
    echo DONE: dist\release\ImageTranslator-Setup-v%APP_VER%.exe
  ) else (
    echo Inno Setup 6 not found. Standalone exe is ready at:
    echo   dist\ImageTranslator\ImageTranslator.exe
    echo Install Inno Setup 6 or push a v* tag to build the installer via GitHub Actions.
  )
)
pause
exit /b 0
:fail
echo.
echo BUILD FAILED - see the messages above.
pause
