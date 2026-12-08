@echo off
setlocal
rem =====================================================================
rem  EMILLION - instalador (Windows 10/11, 64 bits)
rem  Instala TUDO dentro desta pasta, sem mexer no Python do sistema:
rem    .uv\      gerenciador de pacotes uv (so se ele ainda nao existir no PC)
rem    .python\  Python 3.12
rem    .venv\    bibliotecas (PyTorch CPU, stable-baselines3, MetaTrader5...)
rem  Pode rodar de novo quando quiser: so completa o que faltar.
rem    instalar.bat               pergunta se liga o inicio automatico e se ja abre
rem    instalar.bat /sim          responde sim para tudo
rem    instalar.bat /so-ambiente  so o Python e as bibliotecas (sem atalho, autostart nem abrir)
rem =====================================================================
cd /d "%~dp0"
title EMILLION - instalacao
set "MODE=%~1"
set "HERE=%CD%"

echo.
echo === 1/5  uv (instalador de pacotes) ===
set UV=
if exist "%HERE%\.uv\uv.exe" set "UV=%HERE%\.uv\uv.exe"
if not defined UV for /f "delims=" %%U in ('where uv 2^>nul') do if not defined UV set "UV=%%U"
if defined UV goto uv_ok
echo baixando o uv do GitHub oficial: github.com/astral-sh/uv ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; [Net.ServicePointManager]::SecurityProtocol='Tls12'; $z=Join-Path $env:TEMP 'uv-emillion.zip'; Invoke-WebRequest 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile $z -UseBasicParsing; Expand-Archive $z -DestinationPath '.uv' -Force; Remove-Item $z"
if exist "%HERE%\.uv\uv.exe" set "UV=%HERE%\.uv\uv.exe"
if not defined UV goto erro_uv
:uv_ok
echo uv: %UV%

echo.
echo === 2/5  Python 3.12 (dentro da pasta .python) ===
set "UV_PYTHON_INSTALL_DIR=%HERE%\.python"
"%UV%" python install 3.12
if errorlevel 1 goto erro
if exist .venv\Scripts\python.exe goto venv_ok
"%UV%" venv .venv --python 3.12 --python-preference only-managed
if errorlevel 1 goto erro
:venv_ok

echo.
echo === 3/5  bibliotecas (na primeira vez baixa ~300 MB, pode demorar) ===
"%UV%" pip install --python .venv\Scripts\python.exe torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto erro
"%UV%" pip install --python .venv\Scripts\python.exe -r requirements.txt
if errorlevel 1 goto erro
.venv\Scripts\python.exe -c "import torch, stable_baselines3, gymnasium, pandas, MetaTrader5, winrl.team; print('bibliotecas ok - torch', torch.__version__)"
if errorlevel 1 goto erro
if not exist logs mkdir logs
if /i "%MODE%"=="/so-ambiente" goto fim

echo.
echo === 4/5  MetaTrader 5 ===
call :acha_mt5
if not defined MT5 goto sem_mt5
<nul set /p "=%MT5%" > mt5_path.txt
echo MT5 encontrado: %MT5%
goto passo5
:sem_mt5
echo MetaTrader 5 NAO encontrado.
echo   Instale o MT5 da sua corretora (precisa ter o mini indice WIN), abra, faca login na conta DEMO
echo   e rode este instalar.bat de novo. Abrindo a pagina de download oficial...
start "" https://www.metatrader5.com/pt/download

:passo5
echo.
echo === 5/5  atalho e inicio automatico ===
powershell -NoProfile -Command "$d=[Environment]::GetFolderPath('Desktop'); Set-Content -Path (Join-Path $d 'Escritorio Emillion.url') -Value @('[InternetShortcut]','URL=http://localhost:8877/') -Encoding ASCII"
echo atalho "Escritorio Emillion" criado na area de trabalho (http://localhost:8877)
set R=S
if /i not "%MODE%"=="/sim" set /p "R=Ligar o inicio automatico com o Windows? [S/n] "
call :primeira R
if /i not "%R%"=="n" call "%HERE%\ligar_autostart.bat" /quieto
set R=S
if /i not "%MODE%"=="/sim" set /p "R=Abrir tudo agora? [S/n] "
call :primeira R
if /i "%R%"=="n" goto fim
start "EMILLION treino" /min "%HERE%\iniciar_tudo.bat"
echo Subindo... em ~1 minuto o escritorio abre em http://localhost:8877

:fim
echo.
echo ================== PRONTO ==================
echo  Escritorio:  http://localhost:8877   (forward test na demo: http://localhost:8878)
echo  Subir tudo:  iniciar_tudo.bat        Inicio automatico: ligar_autostart.bat / desligar_autostart.bat
echo  Primeiro treino: varias horas ate o time ficar bom. Leia o README.md (passo a passo).
echo ============================================
if /i not "%MODE%"=="/so-ambiente" pause
exit /b 0

:primeira
rem so a primeira letra da resposta, sem espacos ("n ", " N", "nao" viram n)
call set "%1=%%%1: =%%"
call set "%1=%%%1:~0,1%%"
exit /b 0

:acha_mt5
set MT5=
if exist mt5_path.txt set /p MT5=<mt5_path.txt
if defined MT5 if not exist "%MT5%" set MT5=
if defined MT5 exit /b 0
for /f "delims=" %%P in ('powershell -NoProfile -Command "(Get-Process terminal64 -ErrorAction SilentlyContinue | Select-Object -First 1).Path"') do if not defined MT5 set "MT5=%%P"
if defined MT5 exit /b 0
for /d %%D in ("%ProgramFiles%\*MetaTrader*" "%ProgramFiles%\*MT5*") do if not defined MT5 if exist "%%~D\terminal64.exe" set "MT5=%%~D\terminal64.exe"
exit /b 0

:erro_uv
echo.
echo ERRO: nao consegui baixar o uv. Confira a internet ou instale manualmente: https://docs.astral.sh/uv/
pause
exit /b 1
:erro
echo.
echo ERRO na instalacao (veja a mensagem acima). Rode o instalar.bat de novo; ele continua de onde parou.
if /i not "%MODE%"=="/so-ambiente" pause
exit /b 1
