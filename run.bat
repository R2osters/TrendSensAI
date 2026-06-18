@echo off
REM ============================================================
REM  TrendSensAI - Lanceur automatique (double-cliquer pour demarrer)
REM
REM  Ce script :
REM    1. Verifie la fraicheur des donnees (predictions + sentiment)
REM    2. Regenere ce qui est trop vieux (> 24h)
REM    3. Lance Streamlit et ouvre le navigateur
REM
REM  Arguments forwardes vers launch_trendsensai.py :
REM    run.bat --max-age 6       (refresh si > 6h)
REM    run.bat --no-refresh      (skip refresh)
REM ============================================================

cd /d "%~dp0"

set PYTHON_EXE=C:\Users\compg\anaconda3\python.exe

if not exist "%PYTHON_EXE%" (
    echo.
    echo ERREUR : Python introuvable a %PYTHON_EXE%
    echo Verifie que ton Anaconda est bien installe.
    echo.
    pause
    exit /b 1
)

"%PYTHON_EXE%" launch_trendsensai.py %*

if errorlevel 1 (
    echo.
    echo Le launcher a quitte avec une erreur.
    pause
)
