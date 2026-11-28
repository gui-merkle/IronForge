@echo off
cd /d "%~dp0"
if "%~1"=="" (
  echo Uso: exemplo_analise.bat "C:\videos\exemplo.mp4" squat
  pause
  exit /b 1
)
set EXERCISE=%~2
if "%EXERCISE%"=="" set EXERCISE=squat
".venv\Scripts\python.exe" -m ironforge.cli analyze --video "%~1" --exercise %EXERCISE%
pause
