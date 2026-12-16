@echo off
setlocal
where pythonw.exe >nul 2>&1
if errorlevel 1 (
    echo Python for Windows is required. See README.md for setup.
    pause
    exit /b 1
)
python.exe -c "import av, cv2, numpy, tkinter, PIL" >nul 2>&1
if errorlevel 1 (
    echo Install the dependencies first: python -m pip install -r "%~dp0requirements.txt"
    pause
    exit /b 1
)
if /i "%~1"=="practice" (
    start "" pythonw.exe -B "%~dp0app.py"
) else (
    start "" pythonw.exe -B "%~dp0app.py" --autoplay
)
