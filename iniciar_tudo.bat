@echo off
rem EMILLION: sobe tudo (MT5 + painel + gravador de fluxo + analogos). O ligar_autostart.bat faz o Windows
rem rodar este arquivo sozinho a cada logon. Se algo cair, espera um pouco e sobe de novo.
rem Janelas (minimizadas):
rem   EMILLION painel  : escritorio e paineis em http://localhost:8878 (a 8877 antiga mostra o mesmo)
rem   EMILLION fluxo   : gravador de ticks e book do WIN/WDO (scripts\gravar_fluxo.py)
rem   EMILLION analogos: previsao por analogos ao vivo, so no papel (scripts\analogos_ao_vivo.py)
rem O time de aprendizado por reforco (treino e demo) foi aposentado em 2026-12-09; os modelos estao em arquivo_rl\.
rem Para parar: feche as janelas EMILLION.
rem Nao edite este arquivo com as janelas abertas: o cmd le o .bat enquanto roda.
cd /d "%~dp0"
if not exist logs mkdir logs
if not exist .venv\Scripts\python.exe goto sem_instalacao
if not "%~1"=="" goto run
call :abre_mt5
start "EMILLION painel" /min "%~f0" painel painel
start "EMILLION painel antigo" /min "%~f0" painel8877 painel8877
start "EMILLION fluxo" /min "%~f0" fluxo fluxo
start "EMILLION analogos" /min "%~f0" analogos analogos
exit /b 0

:run
title EMILLION %~2
set CMD=
if "%~1"=="painel" set CMD=scripts\painel.py 8878 0.0.0.0
if "%~1"=="painel8877" set CMD=scripts\painel.py 8877 0.0.0.0
if "%~1"=="fluxo" set CMD=scripts\gravar_fluxo.py
if "%~1"=="analogos" set CMD=scripts\analogos_ao_vivo.py
if not defined CMD exit /b 1
set LOG=logs\autostart_%~2.log
:loop
echo [%date% %time%] iniciando %CMD% >> %LOG%
.venv\Scripts\python.exe -u -W ignore %CMD% >> %LOG% 2>&1
echo [%date% %time%] saiu com codigo %errorlevel%, reiniciando em 60s >> %LOG%
timeout /t 60 /nobreak > nul
goto loop

:abre_mt5
start "EMILLION demo" /min "%~f0" megazord_demo.ini demo
start "EMILLION fluxo" /min "%~f0" fluxo fluxo
start "EMILLION analogos" /min "%~f0" analogos analogos
set LOG=logs\autostart.log
:treino
for %%I in (megazord.ini megazord_m5x.ini) do (
  echo [%date% %time%] iniciando %%I >> %LOG%
  .venv\Scripts\python.exe -u -W ignore scripts\run.py %%I >> %LOG% 2>&1
  timeout /t 20 /nobreak > nul
)
goto treino

:run
title EMILLION %~2
set CMD=scripts\run.py %~1
if "%~1"=="fluxo" set CMD=scripts\gravar_fluxo.py
if "%~1"=="analogos" set CMD=scripts\analogos_ao_vivo.py
set LOG=logs\autostart_%~2.log
:loop
if not "%~2"=="demo" goto roda
if exist team_demo\congelado.json goto roda
echo [%date% %time%] demo aguardando um time congelado: rode .venv\Scripts\python scripts\congelar_demo.py >> %LOG%
timeout /t 600 /nobreak > nul
goto loop
:roda
echo [%date% %time%] iniciando %CMD% >> %LOG%
.venv\Scripts\python.exe -u -W ignore %CMD% >> %LOG% 2>&1
echo [%date% %time%] saiu com codigo %errorlevel%, reiniciando em 60s >> %LOG%
timeout /t 60 /nobreak > nul
goto loop

:abre_mt5
tasklist /fi "imagename eq terminal64.exe" | find /i "terminal64.exe" > nul && exit /b 0
set MT5=
if exist mt5_path.txt set /p MT5=<mt5_path.txt
if defined MT5 if not exist "%MT5%" set MT5=
if not defined MT5 if exist "%ProgramFiles%\MetaTrader 5\terminal64.exe" set "MT5=%ProgramFiles%\MetaTrader 5\terminal64.exe"
if not defined MT5 goto sem_mt5
start "" /min "%MT5%"
rem da tempo do MT5 logar antes do primeiro download de dados
timeout /t 45 /nobreak > nul
exit /b 0
:sem_mt5
echo [%date% %time%] MetaTrader 5 nao encontrado: instale e rode o instalar.bat de novo >> logs\autostart.log
exit /b 0

:sem_instalacao
echo Falta instalar: rode o instalar.bat primeiro.
pause
exit /b 1
