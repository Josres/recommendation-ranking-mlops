@echo off
REM ============================================================================
REM Fashion Recommendation MLOps Platform - Setup Script
REM ============================================================================
REM
REM This script sets up the development environment:
REM   1. Creates virtual environment
REM   2. Installs all dependencies
REM   3. Runs initial data preparation
REM
REM Usage: Just double-click this file!
REM ============================================================================

echo.
echo ============================================
echo   Fashion Recommendation MLOps Platform
echo   Development Setup
echo ============================================
echo.

REM Change to project root directory
cd /d "%~dp0.."

REM Check Python version
python --version 2>nul || (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.11+ from https://www.python.org/downloads/
    pause
    exit /b 1
)

REM Create virtual environment
echo.
echo [1/4] Creating virtual environment...
if exist ".venv" (
    echo Virtual environment already exists, skipping...
) else (
    python -m venv .venv
    echo Virtual environment created!
)

REM Activate virtual environment
call .venv\Scripts\activate.bat

REM Install dependencies
echo.
echo [2/4] Installing dependencies...
pip install --upgrade pip
pip install -r requirements.txt
pip install rich  # For better demo output

REM Run data preparation
echo.
echo [3/4] Preparing sample data...
python -m src.data.download_dataset
python -m src.data.prepare_interactions

REM Build features
echo.
echo [4/4] Building features...
python -m src.features.build_features

echo.
echo ============================================
echo   Setup Complete!
echo ============================================
echo.
echo Next steps:
echo   1. Run the demo: scripts\run_demo.bat
echo   2. Or manually:
echo      - Activate: .venv\Scripts\activate
echo      - Train: python -m src.models.train_baseline
echo      - Serve: python -m uvicorn src.api.main:app
echo.
pause
