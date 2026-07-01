@echo off
echo ============================================
echo  EduAI Demo Launcher
echo ============================================
echo.

REM Check for HF_TOKEN environment variable
if "%HF_TOKEN%"=="" (
    echo [WARNING] HF_TOKEN not set. Question generation may fail for private models.
    echo  Set it with:  set HF_TOKEN=hf_your_token_here
    echo.
)

echo [1/2] Starting AKT Recommendation API on http://localhost:8000 ...
start "AKT API" cmd /k "cd /d %~dp0 && python api.py"

timeout /t 3 /nobreak >nul

echo [2/2] Opening demo in browser...
start "" "http://localhost:8000/demo/index.html"

echo.
echo Demo is running!
echo   API docs:  http://localhost:8000/docs
echo   Demo site: http://localhost:8000/demo/index.html
echo.
pause
