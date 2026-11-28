@echo off
setlocal
cd /d "%~dp0"
echo ============================================
echo   IronForge ^| Instalacao NVIDIA GPU CUDA
echo ============================================
if not exist ".venv\Scripts\python.exe" (
  echo Execute instalar_windows.bat antes deste arquivo.
  pause
  exit /b 1
)
where nvidia-smi >nul 2>&1
if errorlevel 1 (
  echo AVISO: nvidia-smi nao encontrado no PATH. Confirme a instalacao do driver NVIDIA.
) else (
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
)
echo.
echo Este processo remove onnxruntime CPU e instala ONNX Runtime GPU 1.31.0.
echo As DLLs CUDA/cuDNN serao baixadas como dependencias quando disponiveis.
echo Feche a interface Streamlit antes de continuar.
pause
".venv\Scripts\python.exe" -m pip uninstall -y onnxruntime onnxruntime-gpu
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install --upgrade "onnxruntime-gpu[cuda,cudnn]==1.31.0"
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m ironforge.cli doctor --device cuda
if errorlevel 1 goto fail
echo.
echo Provedor encontrado. Abra a interface, escolha CUDA e teste com video real.
echo Caso haja falha ao carregar o modelo, atualize o driver NVIDIA.
pause
exit /b 0
:fail
echo.
echo Falha de instalacao ou diagnostico. CPU continua sendo alternativa;
echo para restaurar CPU, rode instalar_windows.bat.
pause
exit /b 1
