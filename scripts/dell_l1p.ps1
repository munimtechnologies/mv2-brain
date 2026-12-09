# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
#
# L1p (a 17M pilot of the look-up stage, and the rehearsal of L1's pipeline) on the Dell's
# GTX 1050. Needs E2's arm B checkpoint (runs\e2\B_muon_fresh\best.pt) and the verified
# babylm26-strict-v1 tokenizer. Public data only (SQuAD 2.0, CC BY-SA 4.0). Every step is
# skipped when its output exists, so it is safe to start again. Copies small result files
# (never .pt weights) to a downloads folder.
# Start it detached and hidden:
#   Start-Process -WindowStyle Hidden powershell.exe -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','E:\mv2-brain\code\scripts\dell_l1p.ps1'
# Progress: E:\mv2-brain\l1p-status.txt
param(
  [string]$Root = "E:\mv2-brain",
  [string]$Downloads = "E:\MV2-Pursuit\work\hands-downloads\own-brain-l1p"
)
$ErrorActionPreference = "Continue"
$py = Join-Path $Root "venv\Scripts\python.exe"
$code = Join-Path $Root "code"
$stage1 = Join-Path $Root "data\babylm26-strict-v1"
$sq = Join-Path $Root "data\squad2"
$raw = Join-Path $Root "data\squad-lookup-v1-jsonl"
$tokd = Join-Path $Root "data\squad-lookup-v1"
$init = Join-Path $Root "runs\e2\B_muon_fresh\best.pt"
$run = Join-Path $Root "runs\l1p"
$evalStart = Join-Path $Root "runs\l1p-eval-start.json"
$evalEnd = Join-Path $Root "runs\l1p-eval.json"
$status = Join-Path $Root "l1p-status.txt"
function Say([string]$m) { "$((Get-Date).ToUniversalTime().ToString('s'))Z $m" | Add-Content -Path $status }

$lockPath = Join-Path $Root "l1p.lock"
try { $lock = [System.IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None') }
catch { Say "another dell_l1p is running; exiting"; exit 3 }

try { (Get-Process -Id $PID).PriorityClass = 'BelowNormal' } catch {}
Say "dell_l1p started (code $(git -C $code rev-parse --short HEAD 2>$null))"

foreach ($f in @($init, (Join-Path $stage1 "tokenizer.json"), (Join-Path $code "brain\lookup_eval.py"), (Join-Path $code "configs\l1p-17m.json"))) {
  if (-not (Test-Path $f)) { Say "missing $f; stopping"; $lock.Close(); exit 2 }
}
Push-Location $code

# 1. SQuAD 2.0 -> look-up conversations (CPU, a few minutes), then masked token files.
if (-not (Test-Path (Join-Path $raw "manifest.json"))) {
  & $py -m brain.lookup_data fetch --dest $sq 1> (Join-Path $Root "l1p-fetch.json") 2> (Join-Path $Root "l1p-fetch.err")
  Say "SQuAD fetch exit $LASTEXITCODE"
  & $py -m brain.lookup_data build --train (Join-Path $sq "train-v2.0.json") --dev (Join-Path $sq "dev-v2.0.json") `
      --out $raw 1> (Join-Path $Root "l1p-build.json") 2> (Join-Path $Root "l1p-build.err")
  Say "look-up data build exit $LASTEXITCODE"
}
if (-not (Test-Path (Join-Path $raw "manifest.json"))) { Say "no look-up data; stopping"; Pop-Location; $lock.Close(); exit 2 }
if (-not (Test-Path (Join-Path $tokd "manifest.json"))) {
  & $py -m brain.dialog build (Join-Path $raw "train.jsonl") --tokenizer (Join-Path $stage1 "tokenizer.json") `
      --out $tokd --version squad-lookup-v1 1> (Join-Path $Root "l1p-tokens.json") 2> (Join-Path $Root "l1p-tokens.err")
  Say "token build exit $LASTEXITCODE"
}
if (-not (Test-Path (Join-Path $tokd "manifest.json"))) { Say "no token files; stopping"; Pop-Location; $lock.Close(); exit 2 }

# 2. The starting weights on 300 questions of each kind (the 'before'; also the first real
#    test of brain.lookup_eval on real files, in minutes).
if (-not (Test-Path $evalStart)) {
  & $py -m brain.lookup_eval (Join-Path $raw "dev.jsonl") --tokenizer (Join-Path $tokd "tokenizer.json") --ckpt $init `
      --device cuda --batch-size 16 --per-kind 300 --out $evalStart 1> (Join-Path $Root "l1p-eval-start.log") 2> (Join-Path $Root "l1p-eval-start.err")
  Say "eval of the starting weights exit $LASTEXITCODE"
}

# 3. One pass of the look-up stage (about 25M tokens; about 1.5 h at the card's speed).
$done = $false
$summary = Join-Path $run "summary.json"
if (Test-Path $summary) {
  try { $done = ((Get-Content $summary -Raw | ConvertFrom-Json).status -eq "done") } catch {}
}
if (-not $done) {
  Say "L1p training starting"
  & $py -m brain.train --config (Join-Path $code "configs\l1p-17m.json") --data $tokd --out $run --init-from $init `
      --device cuda --min-free-gb 1.5 --wait-hours 6 --evals-dir (Join-Path $Root "evals") `
      1> (Join-Path $Root "l1p-train.log") 2> (Join-Path $Root "l1p-train.err")
  Say "L1p training exit $LASTEXITCODE"
}

# 4. The full SQuAD 2.0 dev set, the frozen way (same scorer and thresholds as L1).
if ((Test-Path (Join-Path $run "best.pt")) -and -not (Test-Path $evalEnd)) {
  & $py -m brain.lookup_eval (Join-Path $raw "dev.jsonl") --tokenizer (Join-Path $tokd "tokenizer.json") `
      --ckpt (Join-Path $run "best.pt") --device cuda --batch-size 16 --out $evalEnd `
      --rows-out (Join-Path $Root "runs\l1p-rows.jsonl") 1> (Join-Path $Root "l1p-eval.log") 2> (Join-Path $Root "l1p-eval.err")
  Say "L1p eval exit $LASTEXITCODE"
}
Pop-Location

New-Item -ItemType Directory -Force -Path $Downloads | Out-Null
foreach ($f in "l1p-status.txt", "l1p-fetch.json", "l1p-build.json", "l1p-build.err", "l1p-tokens.json", "l1p-tokens.err",
               "l1p-eval-start.log", "l1p-eval-start.err", "l1p-train.err", "l1p-eval.log", "l1p-eval.err") {
  $p = Join-Path $Root $f
  if (Test-Path $p) { Copy-Item $p $Downloads -Force }
}
foreach ($p in $evalStart, $evalEnd, (Join-Path $Root "runs\l1p-rows.jsonl"), (Join-Path $raw "manifest.json"), (Join-Path $raw "sample.jsonl"),
               (Join-Path $run "summary.json"), (Join-Path $run "log.jsonl"), (Join-Path $run "minimal_pairs.json")) {
  if (Test-Path $p) {
    $name = $p.Substring($Root.Length).TrimStart('\').Replace('\', '_')
    Copy-Item $p (Join-Path $Downloads $name) -Force
  }
}
Say "results copied to $Downloads"
$lock.Close()
