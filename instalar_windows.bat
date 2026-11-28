@echo off
setlocal
cd /d "%~dp0"
echo ==================================
echo  IronForge ^| Instalacao Python 3.14.4
echo ==================================
py -3.14 -c "import sys; assert sys.version_info[:3] == (3,14,4), 'E necessario Python 3.14.4 exato; encontrado: ' + sys.version" 
if errorlevel 1 (
  echo Instale a versao oficial 3.14.4 em https://www.python.org/downloads/release/python-3144/
  pause
  exit /b 1
)
py -3.14 -m venv .venv
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip uninstall -y onnxruntime-gpu onnxruntime
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -e ".[dev]"
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m ironforge.cli doctor
if errorlevel 1 goto fail
echo INSTALACAO CONCLUIDA. Abra iniciar_interface.bat
pause
exit /b 0
:fail
echo Falha. Leia README.md e copie o erro do terminal.
pause
exit /b 1
