# Run both programs of a logged camera-only run again from its saved messages (u1_cell.Tape), without LLM and without perception, and record
# all poses for sim\u1_playback.py: video\rec\see<seed>_cell.npz (the real wall) and see<seed>_mind_NNN.npz (previews in the wall rebuilt from
# image NNN). Finished recordings are skipped. Log: logs\record_see.log
param([int]$Seed = 300, [string]$Run = 'agent_opus_56see', [int]$To = 9999, [string]$Isaac = 'C:\isaacsim\python.bat')
$repo = Split-Path $PSScriptRoot
$log = "$repo\logs\record_see.log"
function L($m) { Add-Content $log "$(Get-Date -f s) $m" }
$tape = (Get-ChildItem "$repo\data\cell\${Run}_$Seed" | Sort-Object Name | Select-Object -Last 1).FullName
New-Item -ItemType Directory -Force "$PSScriptRoot\rec" | Out-Null
foreach ($k in 'U1_CATCH', 'U1_PLAY', 'U1_VISION', 'U1_PREVIEW', 'U1_SEE_DUMP', 'U1_SHOW_FROM') { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
$env:PYTHONIOENCODING = 'utf-8'; $env:U1_SC = 'irregular'; $env:U1_GRIP = 'A'; $env:U1_RETREAT = 'lift'; $env:U1_ARM = '1'; $env:U1_SEE = 'deepgl'
$env:U1_TAPE = $tape; $env:U1_REPLAY = "$repo\data\results_irregular\${Run}_${Seed}_trace.json"; $env:U1_SHOW_TO = "$To"
foreach ($role in 'cell', 'mind') {
  if (Get-ChildItem "$PSScriptRoot\rec\see${Seed}_$role*.npz" -ErrorAction SilentlyContinue) { continue }
  $env:U1_IO = "$PSScriptRoot\rec\see${Seed}_$role"; $env:U1_REC = "$env:U1_IO.npz"; $env:U1_NAME = "agent_replay_see"; $env:U1_TAG = '_see'
  if ($role -eq 'cell') { Remove-Item Env:U1_ROLE -ErrorAction SilentlyContinue; $agent = 'cell' } else { $env:U1_ROLE = 'twin'; $agent = 'replay' }
  L "start $role $Seed from $tape"
  & $Isaac "$repo\sim\u1_sim_cl.py" --seed $Seed --agent $agent 2>&1 | Select-String -Pattern '\[u1\]|Traceback|Error' | % { Add-Content $log ("  " + $_.Line) }
  L "done $role $Seed"
}
L "END"
