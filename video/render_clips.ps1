# Replay logged runs with the display robot and record the video clips (video\clips), then rebuild data.json and render KO/EN.
# Finished clips are skipped: delete video\clips\<name> to redo one. Needs ffmpeg on PATH. Log: logs\clips.log
param([string]$Isaac = 'C:\isaacsim\python.bat', [switch]$ClipsOnly)
$repo = Split-Path $PSScriptRoot
$c = "$PSScriptRoot\clips"
New-Item -ItemType Directory -Force "$repo\logs", $c | Out-Null
$log = "$repo\logs\clips.log"
function L($m) { Add-Content $log "$(Get-Date -f s) $m" }
# d clip, tr logged run, f/t first/last decision, rt retreat mode, ev every n-th physics step, c catch conveyor
$jobs = @(
  @{d = 'vid_rule300'; tr = 'agent_ikrule_300'; f = '2'; t = '2'; rt = ''; ev = 2; c = '' },
  @{d = 'show_fail_opus300'; tr = 'agent_opus_300'; f = '8'; t = '9'; rt = ''; ev = 2; c = '' },
  @{d = 'show_catch_opus300'; tr = 'agent_opus_300'; f = '8'; t = '9'; rt = ''; ev = 2; c = '1' },
  @{d = 'vid_astralift300'; tr = 'agent_astra_v3lift_300'; f = '12'; t = '13'; rt = 'lift'; ev = 2; c = '' },
  @{d = 'vid_astra300'; tr = 'agent_astra_v3prev_300'; f = '9'; t = '16'; rt = 'lift'; ev = 2; c = '' },
  @{d = 'grid_rule300'; tr = 'agent_ikrule_300'; f = '0'; t = '9999'; rt = ''; ev = 8; c = '' },
  @{d = 'grid_rulelift300'; tr = 'agent_ikrule_lift_300'; f = '0'; t = '9999'; rt = 'lift'; ev = 8; c = '' },
  @{d = 'grid_astralift300'; tr = 'agent_astra_v3lift_300'; f = '0'; t = '9999'; rt = 'lift'; ev = 8; c = '' },
  @{d = 'grid_astraprev300'; tr = 'agent_astra_v3prev_300'; f = '0'; t = '9999'; rt = 'lift'; ev = 8; c = '' }
)
$env:PYTHONIOENCODING = 'utf-8'; $env:U1_SC = 'irregular'; $env:U1_GRIP = 'A'
foreach ($j in $jobs) {
  $dir = "$c\$($j.d)"
  if (Test-Path "$dir.mp4") { continue }
  while (Get-Process kit -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 20 }
  $e = @{U1_SHOW_EYE = '-1.5,-3.9,2.9'; U1_SHOW_TGT = '0.0,-0.2,1.0'; U1_SHOW_FOCAL = '13'; U1_CONV_Y = '-1.55'; U1_RES = '1280x720'; U1_SUB = '2';
    U1_REPLAY = "$repo\data\results_irregular\$($j.tr)_trace.json"; U1_SHOW_FROM = $j.f; U1_SHOW_TO = $j.t; U1_RETREAT = $j.rt; U1_CATCH = $j.c; U1_TAG = "_$($j.d)" }
  foreach ($k in $e.Keys) { if ($e[$k] -eq '') { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } else { Set-Item "Env:$k" $e[$k] } }
  L "start $($j.d)"
  & $Isaac "$repo\sim\u1_sim_cl.py" --seed 300 --agent replay --show $dir --show_every $j.ev 2>&1 | Select-String -Pattern '\[u1\]|Traceback|Error' | % { Add-Content $log ("  " + $_.Line) }
  $pngs = Get-ChildItem $dir -Filter '*.png' -ErrorAction SilentlyContinue | Sort Name
  if ($pngs) { & ffmpeg -y -loglevel error -framerate 30 -start_number ([int]$pngs[0].BaseName) -i "$dir\%05d.png" -c:v libx264 -crf 18 -pix_fmt yuv420p "$dir.mp4" }
  L "done $($j.d) frames=$($pngs.Count)"
}
if (-not $ClipsOnly) {
  & python "$PSScriptRoot\make_data.py" 2>&1 | % { Add-Content $log ("  data: " + $_) }
  cmd /c "$PSScriptRoot\render.cmd"
}
L "END"
