@echo off
rem Liga o inicio automatico: o Windows roda o iniciar_tudo.bat a cada logon.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\autostart.ps1"
if /i not "%~1"=="/quieto" pause
