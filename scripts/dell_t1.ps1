# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
#
# The Dell's queue for the look-up stage (EXPERIMENTS.md: L1p-c, then T1) on its GTX 1050.
# Public data only (SQuAD 2.0, CC BY-SA 4.0; BabyLM text). Every step is skipped when its
# output exists, so it is safe to start again. Copies small result files (never .pt weights)
# to downloads folders. Needs dell_l1p.ps1 to have run (runs\l1p\best.pt, data\squad2 and the
# squad-lookup-v1 files) and E2's arm B (runs\e2\B_muon_fresh\best.pt).
#   0. L1p-c: scripts\dell_l1pc.ps1 (calibration of the L1p pilot), unchanged.
#   1. squad-lookup-v2 (35% twins in train, dev-paired.jsonl), then its masked token files.
#   2. L1p's weights on dev-paired (--calibrate): the before-twins reference.
#   3. Arm A: twins, no replay. Arm B: twins + one step in 4 on stage-1 text. Each: train,
#      the frozen L1 scoring on v1 dev.jsonl, then dev-paired with --calibrate.
# Start it detached and hidden:
#   Start-Process -WindowStyle Hidden powershell.exe -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','E:\mv2-brain\code\scripts\dell_t1.ps1'
# Progress: E:\mv2-brain\t1-status.txt
param(
  [string]$Root = "E:\mv2-brain",
  [string]$Downloads = "E:\MV2-Pursuit\work\hands-downloads\own-brain-t1"
)
$ErrorActionPreference = "Continue"
$py = Join-Path $Root "venv\Scripts\python.exe"
$code = Join-Path $Root "code"
$stage1 = Join-Path $Root "data\babylm26-strict-v1"
$sq = Join-Path $Root "data\squad2"
$raw1 = Join-Path $Root "data\squad-lookup-v1-jsonl"
$raw2 = Join-Path $Root "data\squad-lookup-v2-jsonl"
$tok2 = Join-Path $Root "data\squad-lookup-v2"
$init = Join-Path $Root "runs\e2\B_muon_fresh\best.pt"
$l1p = Join-Path $Root "runs\l1p\best.pt"
$runs = Join-Path $Root "runs"
$status = Join-Path $Root "t1-status.txt"
function Say([string]$m) { "$((Get-Date).ToUniversalTime().ToString('s'))Z $m" | Add-Content -Path $status }

$lockPath = Join-Path $Root "t1.lock"
try { $lock = [System.IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None') }
catch { Say "another dell_t1 is running; exiting"; exit 3 }

try { (Get-Process -Id $PID).PriorityClass = 'BelowNormal' } catch {}
Say "dell_t1 started (code $(git -C $code rev-parse --short HEAD 2>$null))"

foreach ($f in @($init, $l1p, (Join-Path $stage1 "train.bin"), (Join-Path $sq "train-v2.0.json"), (Join-Path $sq "dev-v2.0.json"),
                 (Join-Path $raw1 "dev.jsonl"), (Join-Path $code "configs\t1-17m.json"))) {
  if (-not (Test-Path $f)) { Say "missing $f; stopping"; $lock.Close(); exit 2 }
}
$src = Get-Content (Join-Path $code "brain\lookup_eval.py") -Raw
if ($src -notmatch "def paired_discrimination") { Say "lookup_eval.py is older than v0.1.15; pull first; stopping"; $lock.Close(); exit 2 }

# 0. L1p-c (its own script, lock and downloads folder).
if (-not (Test-Path (Join-Path $runs "l1pc-eval.json"))) {
  Say "L1p-c starting"
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $code "scripts\dell_l1pc.ps1")
  Say "L1p-c exit $LASTEXITCODE"
}

Push-Location $code
# 1. Data.
if (-not (Test-Path (Join-Path $raw2 "manifest.json"))) {
  & $py -m brain.lookup_data build --train (Join-Path $sq "train-v2.0.json") --dev (Join-Path $sq "dev-v2.0.json") `
      --out $raw2 --twin-pct 35 --paired-dev 1> (Join-Path $Root "t1-build.json") 2> (Join-Path $Root "t1-build.err")
  Say "v2 data build exit $LASTEXITCODE"
}
if (-not (Test-Path (Join-Path $raw2 "manifest.json"))) { Say "no v2 data; stopping"; Pop-Location; $lock.Close(); exit 2 }
if (-not (Test-Path (Join-Path $tok2 "manifest.json"))) {
  & $py -m brain.dialog build (Join-Path $raw2 "train.jsonl") --tokenizer (Join-Path $stage1 "tokenizer.json") `
      --out $tok2 --version squad-lookup-v2 1> (Join-Path $Root "t1-tokens.json") 2> (Join-Path $Root "t1-tokens.err")
  Say "v2 token build exit $LASTEXITCODE"
}
if (-not (Test-Path (Join-Path $tok2 "manifest.json"))) { Say "no v2 token files; stopping"; Pop-Location; $lock.Close(); exit 2 }
$tokjson = Join-Path $tok2 "tokenizer.json"
$paired = Join-Path $raw2 "dev-paired.jsonl"

function Score([string]$ckpt, [string]$dev, [string]$out, [string]$tag, [bool]$cal) {
  if ((Test-Path $ckpt) -and -not (Test-Path $out)) {
    $a = @("-m", "brain.lookup_eval", $dev, "--tokenizer", $tokjson, "--ckpt", $ckpt, "--device", "cuda",
           "--batch-size", "16", "--out", $out, "--rows-out", ($out -replace '\.json$', '-rows.jsonl'))
    if ($cal) { $a += "--calibrate" }
    & $py @a 1> (Join-Path $Root "$tag.log") 2> (Join-Path $Root "$tag.err")
    Say "$tag exit $LASTEXITCODE"
  }
}

# 2. The before-twins reference: L1p's weights on the paired set.
Score $l1p $paired (Join-Path $runs "t1-l1p-paired.json") "t1-l1p-paired" $true

# 3. The two arms, one after another.
foreach ($arm in @("a", "b")) {
  $run = Join-Path $runs "t1$arm"
  $done = $false
  $summary = Join-Path $run "summary.json"
  if (Test-Path $summary) { try { $done = ((Get-Content $summary -Raw | ConvertFrom-Json).status -eq "done") } catch {} }
  if (-not $done) {
    $extra = @()
    if ($arm -eq "b") { $extra = @("--replay-data", $stage1, "--replay-every", "4") }
    Say "T1 arm $arm training starting"
    & $py -m brain.train --config (Join-Path $code "configs\t1-17m.json") --data $tok2 --out $run --init-from $init `
        --device cuda --min-free-gb 1.5 --wait-hours 6 --evals-dir (Join-Path $Root "evals") @extra `
        1> (Join-Path $Root "t1$arm-train.log") 2> (Join-Path $Root "t1$arm-train.err")
    Say "T1 arm $arm training exit $LASTEXITCODE"
  }
  Score (Join-Path $run "best.pt") (Join-Path $raw1 "dev.jsonl") (Join-Path $runs "t1$arm-eval.json") "t1$arm-eval" $false
  Score (Join-Path $run "best.pt") $paired (Join-Path $runs "t1$arm-paired.json") "t1$arm-paired" $true
}
Pop-Location

New-Item -ItemType Directory -Force -Path $Downloads | Out-Null
foreach ($f in "t1-status.txt", "t1-build.json", "t1-build.err", "t1-tokens.json", "t1-tokens.err", "t1a-train.err", "t1b-train.err",
               "t1-l1p-paired.err", "t1a-eval.err", "t1a-paired.err", "t1b-eval.err", "t1b-paired.err") {
  $p = Join-Path $Root $f
  if (Test-Path $p) { Copy-Item $p $Downloads -Force }
}
foreach ($p in (Join-Path $runs "t1-l1p-paired.json"), (Join-Path $runs "t1a-eval.json"), (Join-Path $runs "t1a-paired.json"),
               (Join-Path $runs "t1b-eval.json"), (Join-Path $runs "t1b-paired.json"), (Join-Path $raw2 "manifest.json"),
               (Join-Path $tok2 "manifest.json"), (Join-Path $runs "t1a\summary.json"), (Join-Path $runs "t1a\log.jsonl"),
               (Join-Path $runs "t1a\minimal_pairs.json"), (Join-Path $runs "t1b\summary.json"), (Join-Path $runs "t1b\log.jsonl"),
               (Join-Path $runs "t1b\minimal_pairs.json")) {
  if (Test-Path $p) {
    $name = $p.Substring($Root.Length).TrimStart('\').Replace('\', '_')
    Copy-Item $p (Join-Path $Downloads $name) -Force
  }
}
Say "results copied to $Downloads"
$lock.Close()
