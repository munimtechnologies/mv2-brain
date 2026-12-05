# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
#
# E1 on the Dell's GTX 1050: wait for verified data (pulling it from Inspiron as soon as
# its build has finished), run the pre-registered experiment (finished arms are skipped,
# so it is safe to start again), then copy the small result files (never .pt weights)
# to a downloads folder. Start it detached and hidden:
#   Start-Process -WindowStyle Hidden powershell.exe -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','E:\mv2-brain\code\scripts\dell_e1.ps1'
# Progress: E:\mv2-brain\e1-status.txt (and fetch.log while it waits for data)
param(
  [string]$Root = "E:\mv2-brain",
  [string]$Downloads = "E:\MV2-Pursuit\work\hands-downloads\own-brain-e1",
  [double]$DataWaitHours = 36
)
$ErrorActionPreference = "Continue"
$data = Join-Path $Root "data\babylm26-strict-v1"
$py = Join-Path $Root "venv\Scripts\python.exe"
$code = Join-Path $Root "code"
$out = Join-Path $Root "runs\e1"
$status = Join-Path $Root "e1-status.txt"
function Say([string]$m) { "$((Get-Date).ToUniversalTime().ToString('s'))Z $m" | Add-Content -Path $status }

# One copy only.
$lockPath = Join-Path $Root "e1.lock"
try { $lock = [System.IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None') }
catch { Say "another dell_e1 is running; exiting"; exit 3 }

# Low priority for this script and everything it starts.
try { (Get-Process -Id $PID).PriorityClass = 'BelowNormal' } catch {}
Say "dell_e1 started (code $(git -C $code rev-parse --short HEAD 2>$null))"

function Test-Data {
  foreach ($f in "manifest.json", "train.bin", "val.bin", "tokenizer.json") {
    if (-not (Test-Path (Join-Path $data $f))) { return $false }
  }
  try {
    $m = Get-Content (Join-Path $data "manifest.json") -Raw | ConvertFrom-Json
    foreach ($s in "train", "val") {
      $h = (Get-FileHash -Algorithm SHA256 (Join-Path $data "$s.bin")).Hash.ToLower()
      if ($h -ne $m.splits.$s.sha256) { return $false }
    }
    return $true
  } catch { return $false }
}

$deadline = (Get-Date).AddHours($DataWaitHours)
while (-not (Test-Data)) {
  if ((Get-Date) -gt $deadline) { Say "no verified data after $DataWaitHours h; stopping"; exit 2 }
  Say "waiting for verified data in $data"
  # Pull it from Inspiron once its build has finished (brain.fetch; exit 10 = not finished yet).
  Push-Location $code
  & $py -m brain.fetch --dest $data *>> (Join-Path $Root "fetch.log")
  $fetched = ($LASTEXITCODE -eq 0)
  Pop-Location
  if ($fetched) { Say "fetched data from inspiron"; continue }
  Start-Sleep -Seconds 600
}
Say "data verified"

# If an earlier thread already started E1, wait for it instead of starting a second one.
while ($true) {
  $other = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -like "*brain.experiment*" -and $_.ProcessId -ne $PID }
  if (-not $other) { break }
  Say "E1 already running (pid $($other.ProcessId -join ',')); waiting"
  Start-Sleep -Seconds 600
}

$results = Join-Path $out "e1_results.json"
$graded = $false
if (Test-Path $results) {
  try { $graded = [bool]((Get-Content $results -Raw | ConvertFrom-Json).grade.graded) } catch {}
}
if (-not $graded) {
  Say "E1 starting"
  Push-Location $code
  & $py -m brain.experiment e1 --data $data --out $out --evals (Join-Path $Root "evals") --device cuda `
      --min-free-gb 1.5 --wait-hours 6 1> (Join-Path $Root "e1.log") 2> (Join-Path $Root "e1.err")
  Say "E1 exit $LASTEXITCODE"
  Pop-Location
}

New-Item -ItemType Directory -Force -Path $Downloads | Out-Null
foreach ($f in "e1.log", "e1.err", "e1-status.txt", "fetch.log") {
  $p = Join-Path $Root $f
  if (Test-Path $p) { Copy-Item $p $Downloads -Force }
}
if (Test-Path $results) { Copy-Item $results $Downloads -Force }
foreach ($arm in "A_flat6", "B_loop2x3", "C_flat2") {
  $src = Join-Path $out $arm
  if (-not (Test-Path $src)) { continue }
  $dst = Join-Path $Downloads $arm
  New-Item -ItemType Directory -Force -Path $dst | Out-Null
  foreach ($f in "summary.json", "minimal_pairs.json", "log.jsonl") {
    if (Test-Path (Join-Path $src $f)) { Copy-Item (Join-Path $src $f) $dst -Force }
  }
}
Say "results copied to $Downloads"
$lock.Close()
