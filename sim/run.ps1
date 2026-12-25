# One runner for every sim experiment. Runs walls one after another, skips finished ones, waits while another Isaac Sim is open (-NoWait: does not).
# Results: data\results_<Scene>\<name>_<seed>.json    Log: logs\<name>.log
#   -Agent ikrule -Retreat ''                                      agent_ikrule            rule
#   -Agent ikrule -Tag _lift                                       agent_ikrule_lift       rule, lift then pull
#   -Agent astra  -Tag _v3lift -Prompt v3                          agent_astra_v3lift      LLM
#   -Agent astra  -Tag _v3prev -Prompt v3 -Preview                 agent_astra_v3prev      LLM + preview
#   -Agent opus -Tag _56vis_arm -Prompt v3 -Preview -Vision -Model claude-opus-5-6 -Arm   LLM + preview + camera photo, physical KR210
#   ... -Tag _56blind_arm ... -Vision -Blind                       same, but the photo is not sent to the LLM
#   -Agent ruleprev -Preview                                       agent_ruleprev          rule + preview, no LLM
#   -Agent ruleprev -Preview -PrevK 3 -Tag _k3                     agent_ruleprev_k3       same, at most 3 previews per decision
#   -Agent ikrule -Tag _lift_arm -Arm                             agent_ikrule_lift_arm   any -Agent run with the physical KR210 (u1_arm.py)
#   -Agent ikrule -Tag _dump -Arm -See deepgl -Dump             camera images + truth of every turn in data\rgbd\<sensor>_<seed>, to develop u1_see.py
#   -Agent ruleprev -Preview -PrevK 3 -Tag _see -Arm -See deepgl   no true positions: a camera model + u1_see.py feed a rebuilt wall, any -Agent
#   -Closed stab -Look 3 -Retreat ''                               cl_stab_look3           older front-only heuristics
#   -Plan rule -Scene '' -Seeds (100..119) -Retreat '' -Grip ''    rule                    open-loop plan from data\plans
#   -Obs                                                           camera images + tables in data\obs_<Scene>
param([string]$Agent, [string]$Closed, [string]$Plan, [switch]$Obs, [int]$Look = 0, [string]$Tag = '', [int[]]$Seeds = 300..304,
      [string]$Scene = 'irregular', [string]$Retreat = 'lift', [string]$Grip = 'A', [string]$Prompt = '', [switch]$Preview, [int]$PrevK = 0, [switch]$Arm, [switch]$Vision, [switch]$Blind, [string]$Model = '', [string]$See = '', [switch]$Dump, [switch]$NoWait,
      [string]$Isaac = 'C:\isaacsim\python.bat')
$repo = Split-Path $PSScriptRoot
$sfx = if ($Scene) { "_$Scene" } else { '' }
if ($Agent) { $name = "agent_$Agent$Tag"; $a = @('--agent', $Agent) }
elseif ($Closed) { $name = "cl_$Closed" + $(if ($Look) { "_look$Look" }); $a = @('--closed', $Closed, '--look', $Look) }
elseif ($Plan) { $name = $Plan }
elseif ($Obs) { $name = 'obs'; $a = @('--obs') }
else { throw 'give one of -Agent, -Closed, -Plan, -Obs' }
New-Item -ItemType Directory -Force "$repo\logs" | Out-Null
$log = "$repo\logs\$name.log"
function L($m) { Add-Content $log "$(Get-Date -f s) $m" }
$e = @{U1_SC = $Scene; U1_GRIP = $Grip; U1_RETREAT = $Retreat; U1_PROMPT = $Prompt; U1_TAG = $Tag; U1_PREVIEW = $(if ($Preview) { '1' } else { '' })
       U1_RP_K = "$PrevK"; U1_CATCH = ''; U1_VISION = $(if ($Vision) { '1' } else { '' }); U1_AG_MODEL = $Model; U1_VISION_BLIND = $(if ($Blind) { '1' } else { '' }); U1_ARM = $(if ($Arm) { '1' } else { '' }); U1_SEE = $See; PYTHONIOENCODING = 'utf-8'}
foreach ($k in $e.Keys) { if ($e[$k]) { Set-Item "Env:$k" $e[$k] } else { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } }
foreach ($s in $Seeds) {
  $out = if ($Obs) { "$repo\data\obs$sfx\wall_${s}_table.json" } else { "$repo\data\results$sfx\${name}_$s.json" }
  if (Test-Path $out) { continue }
  if ($Plan) { $a = @('--plan', "$repo\data\plans$sfx\${Plan}_$s.json") }
  while (-not $NoWait -and (Get-Process kit -ErrorAction SilentlyContinue)) { Start-Sleep -Seconds 20 }
  if ($Dump) { $env:U1_SEE_DUMP = "$repo\data\rgbd\${See}_$s" } else { Remove-Item Env:U1_SEE_DUMP -ErrorAction SilentlyContinue }
  $t0 = Get-Date
  L "start $name $s"
  $cell = $null
  if ($See -and -not $Dump) {  # camera only: the real container runs as a second program (u1_cell.py)
    $env:U1_IO = "$repo\data\cell\${name}_$s\$(Get-Date -f MMdd_HHmmss)"; $env:U1_NAME = $name
    New-Item -ItemType Directory -Force $env:U1_IO | Out-Null
    Remove-Item Env:U1_ROLE -ErrorAction SilentlyContinue
    $cell = Start-Process $Isaac -PassThru -WindowStyle Hidden -RedirectStandardOutput "$env:U1_IO\cell.log" -RedirectStandardError "$env:U1_IO\cell_err.log" -ArgumentList "$PSScriptRoot\u1_sim_cl.py", '--seed', $s, '--agent', 'cell'
    while (-not $cell.HasExited -and -not (Select-String -Path "$env:U1_IO\cell.log" -Pattern '\[u1\] seed' -Quiet)) { Start-Sleep 1 }  # one start at a time: memory
    $env:HF_HUB_OFFLINE = '1'; New-Item -ItemType Directory -Force "$env:U1_IO\see" | Out-Null
    $eyes = Start-Process python -PassThru -WindowStyle Hidden -RedirectStandardOutput "$env:U1_IO\see.log" -RedirectStandardError "$env:U1_IO\see_err.log" -ArgumentList "$PSScriptRoot\u1_see.py", 'serve', "$env:U1_IO\see"
    $env:U1_ROLE = 'twin'
  }
  & $Isaac "$PSScriptRoot\u1_sim_cl.py" --seed $s @a 2>&1 | Select-String -Pattern '\[u1\]|Traceback|Error' | % { Add-Content $log ("  " + $_.Line) }
  if ($cell) {
    foreach ($p in $cell, $eyes) { if (-not $p.WaitForExit(60000)) { taskkill /T /F /PID $p.Id | Out-Null } }
    Select-String -Path "$env:U1_IO\cell.log" -Pattern '\[u1\] RESULT|Traceback|Error' | % { Add-Content $log ("  cell: " + $_.Line) }
  }
  L "done $name $s $([int]((Get-Date) - $t0).TotalSeconds)s"
}
L "END"
