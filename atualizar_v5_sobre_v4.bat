@echo off
setlocal
cd /d "%~dp0"
echo ==================================================
echo  IRONFORGE V5 - ATUALIZACAO SEGURA SOBRE A V4
echo ==================================================
if "%~1"=="" (
  echo Informe a pasta raiz da V4 como argumento.
  echo Exemplo: atualizar_v5_sobre_v4.bat "C:\IronForge\IronForge_3.14.4"
  pause
  exit /b 2
)
if not exist "%~1\src\ironforge\pipeline\service.py" (
  echo ERRO: caminho de instalacao V4 nao encontrado.
  pause
  exit /b 2
)
if not exist "%~1\.venv\Scripts\python.exe" (
  echo ATENCAO: o ambiente .venv nao foi localizado na pasta de destino.
  echo Execute este script somente sobre uma V4 ja instalada ou use instalacao nova.
  pause
  exit /b 2
)
echo Feche qualquer interface Streamlit antes de atualizar.
echo Origem V5: %~dp0
echo Destino V4: %~1
echo O banco SQLite, uploads, modelos e ambiente virtual serao preservados.
pause
"%~1\.venv\Scripts\python.exe" "%~dp0scripts\update_v4_to_v5.py" "%~1"
if errorlevel 1 goto falha
"%~1\.venv\Scripts\python.exe" -m pip install --no-deps -e "%~1"
if errorlevel 1 (
  echo ATENCAO: O codigo foi copiado, mas a instalacao editavel falhou.
  echo Confira a conexao e execute: .venv\Scripts\python.exe -m pip install -e .
)
echo A atualizacao concluiu. Execute iniciar_interface.bat na pasta atualizada.
pause
exit /b 0
:falha
echo Falha ao copiar ou mesclar arquivos. Consulte a mensagem acima.
pause
exit /b 1
