@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

REM 1. ค้นหา Python
set "PY="
if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
) else (
    REM ถ้ายากให้ใส่ path python ลงไปตรงๆ สามารถ uncomment แล้วแก้ path ตรงนี้ได้
    REM set "CUSTOM_PY=C:\Users\ASUS\miniconda3\python.exe"
    if defined CUSTOM_PY if exist "!CUSTOM_PY!" set "PY=!CUSTOM_PY!"

    if "!PY!"=="" if exist "%USERPROFILE%\miniconda3\python.exe" set "PY=%USERPROFILE%\miniconda3\python.exe"
    if "!PY!"=="" if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
    if "!PY!"=="" if exist "%LocalAppData%\Programs\Python\Python312\python.exe" set "PY=%LocalAppData%\Programs\Python\Python312\python.exe"
    if "!PY!"=="" if exist "%LocalAppData%\Programs\Python\Python311\python.exe" set "PY=%LocalAppData%\Programs\Python\Python311\python.exe"
    if "!PY!"=="" if exist "%LocalAppData%\Programs\Python\Python310\python.exe" set "PY=%LocalAppData%\Programs\Python\Python310\python.exe"
    
    if "!PY!"=="" (
        REM ใช้ python ใน system environment variables เป็นทางเลือกสุดท้าย
        python --version >nul 2>&1
        if %errorlevel% equ 0 set "PY=python"
    )

    if "!PY!"=="" (
      echo ERROR: python.exe not found.
      echo Please install Python and try again.
      pause
      exit /b 1
    )
    
    echo Creating virtual environment...
    "!PY!" -m venv venv
    set "PY=venv\Scripts\python.exe"
)

echo Activating virtual environment...
call venv\Scripts\activate.bat

echo Installing requirements...
"!PY!" -m pip install -r requirements.txt

echo.
echo Starting Server...
echo Using Python: !PY!
echo When you see "Uvicorn running", open:
echo   http://127.0.0.1:8000/dashboard
echo.
"!PY!" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
echo.
pause
