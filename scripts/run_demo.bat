@echo off
REM ============================================================================
REM Fashion Recommendation MLOps Platform - Quick Demo Script
REM ============================================================================
REM
REM This script runs the full demo pipeline:
REM   1. Activates virtual environment
REM   2. Runs the full demo script
REM
REM Usage: Just double-click this file!
REM ============================================================================

echo.
echo ============================================
echo   Fashion Recommendation MLOps Platform
echo   Quick Demo Script
echo ============================================
echo.

REM Change to project root directory
cd /d "%~dp0.."

REM Check if virtual environment exists
if not exist ".venv\Scripts\activate.bat" (
    echo Creating virtual environment...
    python -m venv .venv
    
    echo Installing dependencies...
    call .venv\Scripts\activate.bat
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)

REM Install rich for better output if not installed
pip show rich >nul 2>&1 || pip install rich

REM Run the demo
echo.
echo Running full demo...
echo.
python scripts\run_full_demo.py

echo.
echo ============================================
echo Demo complete! Press any key to exit...
pause >nul
