# Run both programs of a logged camera-only run again from its saved messages (u1_cell.Tape), without LLM and without perception, and record
# all poses for sim\u1_playback.py: video\rec\<Name><seed>_cell.npz (the real wall) and <Name><seed>_mind_NNN.npz (previews in the wall rebuilt from
# image NNN). Finished recordings are skipped. Log: logs\record_<Name>.log
# All five walls of both deciders, real wall only (the opening of video\onetake):
#   & video\record_see.ps1 -Seeds 300,301,302,303,304 -Roles cell
#   & video\record_see.ps1 -Seeds 300,301,302,303,304 -Roles cell -Run agent_ruleprev_seefull -Name rule
param([int[]]$Seeds = 300, [string]$Run = 'agent_opus_56see', [string]$Name = 'see', [string[]]$Roles = @('cell', 'mind'), [int]$To = 9999, [string]$Isaac = 'C:\isaacsim\python.bat')
$repo = Split-Path $PSScriptRoot
$log = "$repo\logs\record_$Name.log"
function L($m) { Add-Content $log "$(Get-Date -f s) $m" }
New-Item -ItemType Directory -Force "$PSScriptRoot\rec" | Out-Null
foreach ($k in 'U1_CATCH', 'U1_PLAY', 'U1_VISION', 'U1_PREVIEW', 'U1_SEE_DUMP', 'U1_SHOW_FROM') { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
$env:PYTHONIOENCODING = 'utf-8'; $env:U1_SC = 'irregular'; $env:U1_GRIP = 'A'; $env:U1_RETREAT = 'lift'; $env:U1_ARM = '1'; $env:U1_SEE = 'deepgl'
$env:U1_SHOW_TO = "$To"
foreach ($Seed in $Seeds) { foreach ($role in $Roles) {
  $tape = (Get-ChildItem "$repo\data\cell\${Run}_$Seed" | Sort-Object Name | Select-Object -Last 1).FullName
  $env:U1_TAPE = $tape; $env:U1_REPLAY = "$repo\data\results_irregular\${Run}_${Seed}_trace.json"
  if (Get-ChildItem "$PSScriptRoot\rec\$Name${Seed}_$role*.npz" -ErrorAction SilentlyContinue) { continue }
  $env:U1_IO = "$PSScriptRoot\rec\$Name${Seed}_$role"; $env:U1_REC = "$env:U1_IO.npz"; $env:U1_NAME = "agent_replay_$Name"; $env:U1_TAG = '_see'
  if ($role -eq 'cell') { Remove-Item Env:U1_ROLE -ErrorAction SilentlyContinue; $agent = 'cell' } else { $env:U1_ROLE = 'twin'; $agent = 'replay' }
  L "start $role $Seed from $tape"
  & $Isaac "$repo\sim\u1_sim_cl.py" --seed $Seed --agent $agent 2>&1 | Select-String -Pattern '\[u1\]|Traceback|Error' | % { Add-Content $log ("  " + $_.Line) }
  L "done $role $Seed"
} }
L "END"
