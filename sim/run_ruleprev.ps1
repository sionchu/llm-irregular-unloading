# Rule + physics preview, no LLM. Same tools and settings as agent_astra_v3prev (lift retreat, preview, hand-off).
#   powershell -File sim\run_ruleprev.ps1 -Seeds 300,301 -K 0      K = max previews per decision (0 = no limit)
# Finished walls are skipped. Log: <repo>\logs\ruleprev.log
param([int[]]$Seeds = 300..304, [int[]]$K = @(0, 3), [string]$Isaac = 'C:\isaacsim\python.bat', [switch]$Repro)
$repo = Split-Path $PSScriptRoot
New-Item -ItemType Directory -Force "$repo\logs" | Out-Null
$log = "$repo\logs\ruleprev.log"
function L($m) { Add-Content $log "$(Get-Date -f s) $m" }
function Run($agent, $tag, $seed) {
  $out = "$repo\data\results_irregular\agent_$agent${tag}_$seed.json"
  if (Test-Path $out) { return }
  while (Get-Process kit -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 20 }
  $env:U1_TAG = $tag
  $t0 = Get-Date
  L "start $agent$tag $seed"
  & $Isaac "$PSScriptRoot\u1_sim_cl.py" --seed $seed --agent $agent 2>&1 | Select-String -Pattern '\[u1\]|Traceback|Error' | % { Add-Content $log ("  " + $_.Line) }
  L "done $agent$tag $seed $([int]((Get-Date) - $t0).TotalSeconds)s"
}
$env:PYTHONIOENCODING = 'utf-8'; $env:U1_SC = 'irregular'; $env:U1_GRIP = 'A'; $env:U1_RETREAT = 'lift'
Remove-Item Env:U1_CATCH, Env:U1_RP_K, Env:U1_PREVIEW -ErrorAction SilentlyContinue
if ($Repro) { Run 'ikrule' '_lift_repro' $Seeds[0] }  # sanity: should match data\results_irregular\agent_ikrule_lift_<seed>.json
$env:U1_PREVIEW = '1'
foreach ($k_ in $K) {
  $env:U1_RP_K = "$k_"
  foreach ($s in $Seeds) { Run 'ruleprev' $(if ($k_) { "_k$k_" } else { '' }) $s }
}
L "END"
