param(
    [string]$Python = 'C:\Users\ktang\anaconda3\envs\lerobot_mesh\python.exe'
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'Python executable not found; pass -Python with an existing Python 3.10+ executable.'
}
$clockRunName = (Get-Date -Format 'yyyyMMdd_HHmmss') + '_' + [guid]::NewGuid().ToString('N').Substring(0,8)
$clockOutput = Join-Path $PSScriptRoot ('runs\' + $clockRunName)
Write-Host ('Clock-only responder log: ' + $clockOutput)
Write-Host 'Start Ubuntu collection within 5 minutes. Keep this terminal open until collection exits.'
Write-Host 'This program does not start the robot server or access devices. Ctrl+C stops this helper.'
& $Python -u -B (Join-Path $PSScriptRoot 'clock_calibration.py') respond --bind 169.254.55.221 --peer 169.254.55.222 --port 33684 --connect-timeout 300 --repeat --out $clockOutput
exit $LASTEXITCODE
