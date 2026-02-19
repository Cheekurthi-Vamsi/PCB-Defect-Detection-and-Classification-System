@echo off
title PCB Training Pipeline
color 0B

echo ============================================================
echo   PCB Defect Detection — Full Training Pipeline
echo   Module 1 → Module 2 → Module 3 (Train) → Module 4 (Eval)
echo ============================================================
echo.

cd /d "%~dp0"

set VENV_PYTHON=%~dp0venv\Scripts\python.exe

if not exist "%VENV_PYTHON%" (
    echo [ERROR] Virtual environment not found.
    echo Run: py -3.12 -m venv venv ^& venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

:: ── MODULE 1: Image Subtraction & Alignment ────────────────────
echo [MODULE 1] Running Image Subtraction ^& Defect Mask Generation...
echo.
"%VENV_PYTHON%" "Image Subtraction\image_subraction.py"
if errorlevel 1 (
    echo [ERROR] Module 1 failed. Check that DeepPCB_dataset exists in Image Subtraction\
    pause
    exit /b 1
)
echo.
echo [MODULE 1] DONE — Aligned images + defect masks generated.
echo.

:: ── MODULE 2: Contour Detection & ROI Extraction ────────────────
echo [MODULE 2] Running Contour Detection ^& ROI Extraction...
echo.
"%VENV_PYTHON%" "Contour Detection and ROI Extraction\roi_ext.py"
if errorlevel 1 (
    echo [ERROR] Module 2 failed.
    pause
    exit /b 1
)
echo.
echo [MODULE 2] DONE — ROI patches extracted and split into train/val/test.
echo.

:: ── MODULE 3: Model Training ───────────────────────────────────
echo [MODULE 3] Training EfficientNetB0 model (this may take 30-60 min)...
echo.
"%VENV_PYTHON%" "Model Training and Evaluation\Train.py"
if errorlevel 1 (
    echo [ERROR] Module 3 failed.
    pause
    exit /b 1
)
echo.
echo [MODULE 3] DONE — Model saved. Training curves and confusion matrix generated.
echo.

:: ── MODULE 4: Evaluation & Prediction Testing ─────────────────
echo [MODULE 4] Running Inference ^& Evaluation on Test Images...
echo.
if exist "Model Training and Evaluation\test_images" (
    "%VENV_PYTHON%" "Model Training and Evaluation\Single_Test.py"
    if errorlevel 1 (
        echo [WARNING] Module 4 evaluation encountered an error. Check Single_Test.py output.
    ) else (
        echo [MODULE 4] DONE — Annotated images and evaluation report saved.
    )
) else (
    echo [MODULE 4] SKIPPED — No test_images\ folder found.
    echo   To run Module 4: create  "Model Training and Evaluation\test_images\"
    echo   and add image pairs named like:  ^<id^>_temp.jpg  +  ^<id^>_test.jpg
)
echo.

echo ============================================================
echo   Training Pipeline COMPLETE!
echo   Model   : Model Training and Evaluation\module3_output\best_model.keras
echo   Eval    : Model Training and Evaluation\module4_output\
echo   Next    : Run run_app.bat to launch the Streamlit web app.
echo ============================================================
pause
