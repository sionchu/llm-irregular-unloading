# Re-run logged physical-arm runs with everything they did in the sim (photos, previews, decisions) and record all poses
# to video\rec\<name>.npz for sim\u1_playback.py. Finished recordings are skipped. Log: logs\record_arm.log
param([string]$Isaac = 'C:\isaacsim\python.bat')
$repo = Split-Path $PSScriptRoot
$log = "$repo\logs\record_arm.log"
New-Item -ItemType Directory -Force "$repo\logs", "$PSScriptRoot\rec" | Out-Null
$jobs = @(
  @{n = 'rule302'; tr = 'agent_ikrule_lift_arm_302'; vis = '' },
  @{n = 'opus302'; tr = 'agent_opus_56vis_arm_302'; vis = '1' }
)
$env:PYTHONIOENCODING = 'utf-8'; $env:U1_SC = 'irregular'; $env:U1_GRIP = 'A'; $env:U1_RETREAT = 'lift'; $env:U1_ARM = '1'
foreach ($k in 'U1_PREVIEW', 'U1_CATCH', 'U1_PLAY') { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
foreach ($j in $jobs) {
  $out = "$PSScriptRoot\rec\$($j.n).npz"
  if (Test-Path $out) { continue }
  $env:U1_REC = $out; $env:U1_TAG = "_$($j.n)"; $env:U1_REPLAY = "$repo\data\results_irregular\$($j.tr)_trace.json"
  if ($j.vis) { $env:U1_VISION = '1' } else { Remove-Item Env:U1_VISION -ErrorAction SilentlyContinue }
  Add-Content $log "$(Get-Date -f s) start $($j.n)"
  & $Isaac "$repo\sim\u1_sim_cl.py" --seed ([int]$j.n.Substring($j.n.Length - 3)) --agent replay 2>&1 | Select-String -Pattern '\[u1\]|Traceback|Error' | % { Add-Content $log ("  " + $_.Line) }
  Add-Content $log "$(Get-Date -f s) done $($j.n)"
}
Add-Content $log "END"
