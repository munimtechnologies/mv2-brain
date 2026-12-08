# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
#
# E2 (Muon vs AdamW on fresh and repeated data) on the Dell's GTX 1050. Needs the verified
# babylm26-strict-v1 data already in place (E1 used it). Finished arms are skipped, so it is
# safe to start again. Copies the small result files (never .pt weights) to a downloads folder.
# Start it detached and hidden:
#   Start-Process -WindowStyle Hidden powershell.exe -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','E:\mv2-brain\code\scripts\dell_e2.ps1'
# Progress: E:\mv2-brain\e2-status.txt
param(
  [string]$Root = "E:\mv2-brain",
  [string]$Downloads = "E:\MV2-Pursuit\work\hands-downloads\own-brain-e2"
)
$ErrorActionPreference = "Continue"
$data = Join-Path $Root "data\babylm26-strict-v1"
$py = Join-Path $Root "venv\Scripts\python.exe"
$code = Join-Path $Root "code"
$out = Join-Path $Root "runs\e2"
$status = Join-Path $Root "e2-status.txt"
function Say([string]$m) { "$((Get-Date).ToUniversalTime().ToString('s'))Z $m" | Add-Content -Path $status }

$lockPath = Join-Path $Root "e2.lock"
try { $lock = [System.IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None') }
catch { Say "another dell_e2 is running; exiting"; exit 3 }

try { (Get-Process -Id $PID).PriorityClass = 'BelowNormal' } catch {}
Say "dell_e2 started (code $(git -C $code rev-parse --short HEAD 2>$null))"

foreach ($f in "manifest.json", "train.bin", "val.bin", "tokenizer.json") {
  if (-not (Test-Path (Join-Path $data $f))) { Say "missing $f in $data; stopping"; $lock.Close(); exit 2 }
}
try {
  $m = Get-Content (Join-Path $data "manifest.json") -Raw | ConvertFrom-Json
  foreach ($s in "train", "val") {
    $h = (Get-FileHash -Algorithm SHA256 (Join-Path $data "$s.bin")).Hash.ToLower()
    if ($h -ne $m.splits.$s.sha256) { Say "$s.bin does not match the manifest; stopping"; $lock.Close(); exit 2 }
  }
} catch { Say "could not verify data: $_"; $lock.Close(); exit 2 }
Say "data verified"

# Never run beside another experiment on this card.
while ($true) {
  $other = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -like "*brain.experiment*" -and $_.ProcessId -ne $PID }
  if (-not $other) { break }
  Say "another experiment is running (pid $($other.ProcessId -join ',')); waiting"
  Start-Sleep -Seconds 600
}

$results = Join-Path $out "e2_results.json"
$graded = $false
if (Test-Path $results) {
  try { $graded = [bool]((Get-Content $results -Raw | ConvertFrom-Json).grade.graded) } catch {}
}
if (-not $graded) {
  Say "E2 starting"
  Push-Location $code
  & $py -m brain.experiment e2 --data $data --out $out --evals (Join-Path $Root "evals") --device cuda `
      --min-free-gb 1.5 --wait-hours 6 1> (Join-Path $Root "e2.log") 2> (Join-Path $Root "e2.err")
  Say "E2 exit $LASTEXITCODE"
  Pop-Location
}

New-Item -ItemType Directory -Force -Path $Downloads | Out-Null
foreach ($f in "e2.log", "e2.err", "e2-status.txt") {
  $p = Join-Path $Root $f
  if (Test-Path $p) { Copy-Item $p $Downloads -Force }
}
if (Test-Path $results) { Copy-Item $results $Downloads -Force }
foreach ($arm in "A_adamw_fresh", "B_muon_fresh", "C_adamw_rep", "D_muon_rep") {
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
