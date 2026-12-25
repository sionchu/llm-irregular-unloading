# Clips of the real wall for the film: shots.json (film.py) -> assets\real_*.mp4. Existing clips are skipped. Log: logs\render_real.log
# -Scale 2 renders at half size for a quick look (assets\ then holds the small ones).
param([int]$Scale = 1, [int]$Sub = 4, [string]$Only = '', [string]$Isaac = 'C:\isaacsim\python.bat')
$repo = Split-Path (Split-Path $PSScriptRoot)
$log = "$repo\logs\render_real.log"
$out = if ($Scale -gt 1) { "$repo\video\clips\onetake_small" } else { "$repo\video\clips\onetake" }
function L($m) { Add-Content $log "$(Get-Date -f s) $m" }
python "$PSScriptRoot\shots.py" $out $Sub $Only 2>&1 | % { L "$_" }
$env:PYTHONIOENCODING = 'utf-8'; $env:U1_SC = 'irregular'; $env:U1_RES = "$(1920 / $Scale)x$(1080 / $Scale)"; $env:U1_PLAY = "$repo\video\rec\shots_onetake.json"
foreach ($k in 'U1_ARM', 'U1_REC', 'U1_VISION', 'U1_REPLAY', 'U1_ROLE', 'U1_TAPE', 'U1_IO', 'U1_SEE') { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
L "start scale $Scale"
& $Isaac "$repo\sim\u1_sim_cl.py" --seed 300 --show $out 2>&1 | Select-String -Pattern '\[u1\]|Traceback|Error' | % { Add-Content $log ("  " + $_.Line) }
L "END"
