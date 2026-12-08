@echo off
rem Desliga o inicio automatico (nao fecha as janelas abertas).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\autostart.ps1" -Desligar
if /i not "%~1"=="/quieto" pause
