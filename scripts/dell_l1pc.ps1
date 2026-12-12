# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
#
# L1p-c (EXPERIMENTS.md): the calibration diagnostic of the L1p pilot on the Dell's GTX 1050.
# No training: L1p's best.pt is scored again on all of SQuAD 2.0 dev with
# brain.lookup_eval --calibrate (p_abstain, the forced answer, AUROC, best-threshold F1).
# Needs dell_l1p.ps1 to have finished (runs\l1p\best.pt and the squad-lookup-v1 files).
# Public data only. Safe to start again: it is skipped when its output exists. Copies the
# small result files (never .pt weights) to a downloads folder.
# Start it detached and hidden:
#   Start-Process -WindowStyle Hidden powershell.exe -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','E:\mv2-brain\code\scripts\dell_l1pc.ps1'
# Progress: E:\mv2-brain\l1pc-status.txt
param(
  [string]$Root = "E:\mv2-brain",
  [string]$Downloads = "E:\MV2-Pursuit\work\hands-downloads\own-brain-l1pc"
)
$ErrorActionPreference = "Continue"
$py = Join-Path $Root "venv\Scripts\python.exe"
$code = Join-Path $Root "code"
$raw = Join-Path $Root "data\squad-lookup-v1-jsonl"
$tokd = Join-Path $Root "data\squad-lookup-v1"
$ckpt = Join-Path $Root "runs\l1p\best.pt"
$out = Join-Path $Root "runs\l1pc-eval.json"
$rows = Join-Path $Root "runs\l1pc-rows.jsonl"
$status = Join-Path $Root "l1pc-status.txt"
function Say([string]$m) { "$((Get-Date).ToUniversalTime().ToString('s'))Z $m" | Add-Content -Path $status }

$lockPath = Join-Path $Root "l1pc.lock"
try { $lock = [System.IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None') }
catch { Say "another dell_l1pc is running; exiting"; exit 3 }

try { (Get-Process -Id $PID).PriorityClass = 'BelowNormal' } catch {}
Say "dell_l1pc started (code $(git -C $code rev-parse --short HEAD 2>$null))"

foreach ($f in @($ckpt, (Join-Path $raw "dev.jsonl"), (Join-Path $tokd "tokenizer.json"))) {
  if (-not (Test-Path $f)) { Say "missing $f; stopping"; $lock.Close(); exit 2 }
}
$src = Get-Content (Join-Path $code "brain\lookup_eval.py") -Raw
if ($src -notmatch "def calibration_summary") { Say "lookup_eval.py has no --calibrate; pull first; stopping"; $lock.Close(); exit 2 }

Push-Location $code
if (-not (Test-Path $out)) {
  Say "calibration eval starting"
  & $py -m brain.lookup_eval (Join-Path $raw "dev.jsonl") --tokenizer (Join-Path $tokd "tokenizer.json") `
      --ckpt $ckpt --device cuda --batch-size 16 --calibrate --out $out --rows-out $rows `
      1> (Join-Path $Root "l1pc-eval.log") 2> (Join-Path $Root "l1pc-eval.err")
  Say "calibration eval exit $LASTEXITCODE"
}
Pop-Location

New-Item -ItemType Directory -Force -Path $Downloads | Out-Null
foreach ($f in "l1pc-status.txt", "l1pc-eval.log", "l1pc-eval.err") {
  $p = Join-Path $Root $f
  if (Test-Path $p) { Copy-Item $p $Downloads -Force }
}
foreach ($p in $out, $rows) {
  if (Test-Path $p) {
    $name = $p.Substring($Root.Length).TrimStart('\').Replace('\', '_')
    Copy-Item $p (Join-Path $Downloads $name) -Force
  }
}
Say "results copied to $Downloads"
$lock.Close()
