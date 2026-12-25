# Physical-arm video: recordings (record_arm.ps1) -> clips -> data -> out\arm_unload_KO.mp4. Finished clips are skipped. Log: logs\render_arm.log
param([string]$Isaac = 'C:\isaacsim\python.bat', [string]$Only = '')
$repo = Split-Path $PSScriptRoot
$log = "$repo\logs\render_arm.log"
function L($m) { Add-Content $log "$(Get-Date -f s) $m" }
Set-Location $PSScriptRoot
if (-not $Only) {
  & "$PSScriptRoot\record_arm.ps1" -Isaac $Isaac
  python arm_shots.py spec 2>&1 | % { L "$_" }
}
$env:PYTHONIOENCODING = 'utf-8'; $env:U1_SC = 'irregular'; $env:U1_RES = '1920x1080'
foreach ($k in 'U1_ARM', 'U1_REC', 'U1_VISION', 'U1_REPLAY') { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
foreach ($run in 'rule302', 'opus302') {
  $env:U1_PLAY = "$PSScriptRoot\rec\$(if ($Only) { $Only } else { 'shots' })_$run.json"  # -Only test: rec\test_<run>.json, clips only
  if (-not (Test-Path $env:U1_PLAY)) { continue }
  L "start $run"
  & $Isaac "$repo\sim\u1_sim_cl.py" --seed 302 --show "$PSScriptRoot\clips\arm" 2>&1 | Select-String -Pattern '\[u1\]|Traceback|Error' | % { Add-Content $log ("  " + $_.Line) }
}
if (-not $Only) {
  if (-not (Test-Path node_modules)) { cmd /c "npm ci --no-audit --no-fund 2>&1" | Select -Last 3 | % { L "$_" } }
  python arm_shots.py data 2>&1 | % { L "$_" }
  cmd /c "npx remotion render Arm-ko out\arm_unload_KO.mp4 --crf 18 --concurrency 4 2>&1" | Select -Last 5 | % { L "$_" }
}
L "END"
