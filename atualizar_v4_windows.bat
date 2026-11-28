@echo off
setlocal
cd /d "%~dp0"
echo ===============================================
echo  IronForge V4 - atualizacao sem reinstalar CUDA
 echo ===============================================
if not exist ".venv\Scripts\python.exe" (
    echo AMBIENTE NAO ENCONTRADO. Copie esta atualizacao sobre a instalacao V3.
    echo Para instalacao nova, rode instalar_windows.bat e depois instalar_gpu_windows.bat.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install "imageio-ffmpeg>=0.6,<1"
if errorlevel 1 goto falha
".venv\Scripts\python.exe" -c "import imageio_ffmpeg; print('FFmpeg pronto:', imageio_ffmpeg.get_ffmpeg_exe())"
if errorlevel 1 goto falha
echo.
echo Atualizacao pronta. Abra iniciar_interface.bat.
echo Seu onnxruntime-gpu, CUDA e videos antigos nao foram alterados.
pause
exit /b 0
:falha
echo Falha ao instalar o FFmpeg. Verifique acesso a internet e o erro acima.
pause
exit /b 1
