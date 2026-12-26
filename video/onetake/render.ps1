# The whole film. Needs the recordings video\rec\see300..304_cell.npz and rule300..304_cell.npz (video\record_see.ps1), Node, ffmpeg, and Python with numpy and scipy. Log: logs\onetake.log
#   film.py (shots, index.html) -> Isaac Sim clips of the real wall (existing ones are kept) -> assets\real_*.mp4, race.py: assets\race.mp4 -> HyperFrames -> video\out\one_thought.mp4, smaller: media\one_thought.mp4
# -Scale 2 renders the clips at half size for a quick look, -NoFilm stops after them.
param([int]$Scale = 1, [int]$Sub = 4, [string]$Only = '', [switch]$NoFilm, [string]$Isaac = 'C:\isaacsim\python.bat')
$repo = Split-Path (Split-Path $PSScriptRoot)
$log = "$repo\logs\onetake.log"
$out = if ($Scale -gt 1) { "$repo\video\clips\onetake_small" } else { "$repo\video\clips\onetake" }
function L($m) { Add-Content $log "$(Get-Date -f s) $m" }
$env:HYPERFRAMES_NO_TELEMETRY = '1'
Push-Location $PSScriptRoot
if (-not (Test-Path node_modules)) { npm install --no-audit --no-fund 2>&1 | % { L "$_" } }
node setup.mjs
python film.py 2>&1 | % { L "$_" }
Pop-Location
python "$PSScriptRoot\shots.py" $out $Sub $Only 2>&1 | % { L "$_" }
$env:PYTHONIOENCODING = 'utf-8'; $env:U1_SC = 'irregular'
foreach ($k in 'U1_ARM', 'U1_REC', 'U1_VISION', 'U1_REPLAY', 'U1_ROLE', 'U1_TAPE', 'U1_IO', 'U1_SEE') { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
L "start scale $Scale"
foreach ($kind in 'shots', 'pairs') { foreach ($rec in 'see', 'rule') {  # full frames and halves (960 px wide), from the recordings of both runs
  $env:U1_PLAY = "$repo\video\rec\shots_onetake_${kind}_$rec.json"; $env:U1_RES = "$($(if ($kind -eq 'pairs') { 960 } else { 1920 }) / $Scale)x$(1080 / $Scale)"
  if (-not ((Get-Content $env:U1_PLAY -Raw | ConvertFrom-Json).shots | ? { -not (Test-Path "$out\$($_.name).mp4") })) { continue }
  & $Isaac "$repo\sim\u1_sim_cl.py" --seed 300 --show $out 2>&1 | Select-String -Pattern '\[u1\]|Traceback|Error' | % { Add-Content $log ("  " + $_.Line) }
} }
Copy-Item "$out\real_*.mp4", "$out\pair_*.mp4" "$PSScriptRoot\assets\" -Force
Push-Location $PSScriptRoot
$race = "$repo\video\clips\race"; $env:U1_RES = '504x776'
python race.py shots $race 2>&1 | % { L "$_" }
foreach ($k in 'rule', 'opus') { foreach ($s in 300..304) {
  $env:U1_PLAY = "$repo\video\rec\shots_race_$k$s.json"
  if ((Test-Path "$race\$k$s.mp4") -or -not (Test-Path $env:U1_PLAY)) { continue }
  & $Isaac "$repo\sim\u1_sim_cl.py" --seed $s --show $race 2>&1 | Select-String -Pattern '\[u1\]|Traceback|Error' | % { Add-Content $log ("  " + $_.Line) }
} }
python race.py grid $race 2>&1 | % { L "$_" }
python film.py 2>&1 | Select-Object -Last 1 | % { L "$_" }  # index.html now plays the clips
if (-not $NoFilm) {
  New-Item -ItemType Directory -Force "$repo\video\out" | Out-Null
  npx -y hyperframes@0.10.71 render --quality delivery --fps 30 --output "$repo\video\out\one_thought.mp4" 2>&1 | Select-Object -Last 5 | % { L "$_" }
  ffmpeg -y -loglevel error -i "$repo\video\out\one_thought.mp4" -c:v libx264 -preset slow -crf 28 -pix_fmt yuv420p -c:a copy -movflags +faststart "$repo\media\one_thought.mp4"
}
Pop-Location
L "END"
