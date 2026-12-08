# Liga/desliga o inicio automatico do EMILLION no logon do Windows (usado por ligar_autostart.bat e desligar_autostart.bat).
# Usa o Agendador de Tarefas (tarefa EMILLION); se ele recusar, cai para a pasta Inicializar do usuario.
param([switch]$Desligar)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$bat = Join-Path $root 'iniciar_tudo.bat'
$startup = Join-Path ([Environment]::GetFolderPath('Startup')) 'EMILLION.bat'

if ($Desligar) {
    if (Get-ScheduledTask -TaskName EMILLION -ErrorAction SilentlyContinue) { Unregister-ScheduledTask -TaskName EMILLION -Confirm:$false }
    Remove-Item $startup -ErrorAction SilentlyContinue
    'inicio automatico DESLIGADO. As janelas EMILLION abertas continuam: feche-as para parar agora.'
    return
}
try {
    $a = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument "/c start `"EMILLION`" /min `"$bat`"" -WorkingDirectory $root
    $t = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
    $s = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName EMILLION -Action $a -Trigger $t -Settings $s -Force `
        -Description 'EMILLION: sobe MT5, treino, demo e gravador de fluxo no logon' | Out-Null
    Remove-Item $startup -ErrorAction SilentlyContinue
    "inicio automatico LIGADO: tarefa EMILLION no Agendador (logon de $env:USERNAME) -> $bat"
} catch {
    Set-Content -Path $startup -Value "@start `"EMILLION`" /min `"$bat`"" -Encoding ASCII
    "O Agendador recusou ($($_.Exception.Message)). Liguei pela pasta Inicializar: $startup"
}
