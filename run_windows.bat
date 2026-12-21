@echo off
cd /d %~dp0
python -c "import PySide6, google.genai, cv2, onnxruntime" 2>nul
if errorlevel 1 (
  echo Installing required packages...
  python -m pip install -r requirements.txt
)
start "" pythonw gui.py
