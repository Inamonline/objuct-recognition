@echo off
echo ---------------------------------------------------------
echo Installing Project Dependencies...
echo ---------------------------------------------------------

:: Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python is not installed or not added to PATH.
    pause
    exit /b
)

:: Upgrade pip and install requirements
echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing libraries from requirements.txt...
python -m pip install -r requirements.txt

echo ---------------------------------------------------------
echo Setup Complete! You can now run your Python script.
echo ---------------------------------------------------------
pause
