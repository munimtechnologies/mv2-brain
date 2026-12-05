#!/usr/bin/env bash
# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
#
# MV2's brain on the Blade (WSL Ubuntu, as root): wait for the data, measure B1, then
# train S1 (configs/base-100m.json) in polite sessions until it is done. Start it from
# Windows so the WSL VM stays up exactly as long as the work runs, for example:
#   Start-Process -WindowStyle Hidden wsl.exe -ArgumentList '-d','Ubuntu','-u','root','--','bash','/root/mv2-brain/code/scripts/blade_chain.sh'
#
# Sharing rules it keeps:
# - it never stops, unloads or slows anything else; it only uses free VRAM (--min-free-gb);
# - it yields the card within seconds when the nightly own_cycle starts (own-cycle-train
#   unit active), when $ROOT/YIELD exists, or when free VRAM drops under YIELD_FREE_GB
#   (someone else needs memory), and waits for own_cycle to finish before going on;
# - one session at a time; a lock file stops a second copy.
# While it waits for data it pulls the finished dataset from Inspiron itself
# (brain.fetch: only after Inspiron's prep.done says "exit 0", sha256-checked).
# Everything it writes stays under $ROOT. Progress: $ROOT/chain.log and $ROOT/reports/.
set -u
ROOT=${BRAIN_ROOT:-/root/mv2-brain}
DATA=${DATA:-$ROOT/data/babylm26-strict-v1}
RUN=${RUN:-$ROOT/runs/base-100m-v1}
CONFIG=${CONFIG:-configs/base-100m.json}
SESSION_HOURS=${SESSION_HOURS:-3}
MAX_WALL_HOURS=${MAX_WALL_HOURS:-48}
DATA_WAIT_HOURS=${DATA_WAIT_HOURS:-36}
MIN_FREE_GB=${MIN_FREE_GB:-4.0}
YIELD_FREE_GB=${YIELD_FREE_GB:-0.4}
PY=$ROOT/venv/bin/python
LOG=$ROOT/chain.log
REPORTS=$ROOT/reports
mkdir -p "$REPORTS" "$ROOT/evals"
exec 9>"$ROOT/chain.lock"
if ! flock -n 9; then echo "another blade_chain is running" >&2; exit 3; fi
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
own_cycle_busy() {
  systemctl is-active --quiet own-cycle-train 2>/dev/null && return 0
  systemctl --user is-active --quiet own-cycle-train 2>/dev/null && return 0
  return 1
}
# Quiet window (UTC hours): no session starts in it or runs into it, so own_cycle's
# nightly training (seen 09:23-12:11Z on 2026-12-05) always finds the card free.
QUIET_START_UTC=${QUIET_START_UTC:-8}
QUIET_END_UTC=${QUIET_END_UTC:-13}
# Prints the minutes a session may run from now (0 when inside the quiet window).
minutes_before_quiet() {
  local now qs qe to_quiet
  now=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) ))
  qs=$(( QUIET_START_UTC * 60 )); qe=$(( QUIET_END_UTC * 60 ))
  if [ "$now" -ge "$qs" ] && [ "$now" -lt "$qe" ]; then echo 0; return; fi
  to_quiet=$(( (qs - now + 1440) % 1440 - 30 ))  # margin for the up-to-15-minute VRAM wait
  [ "$to_quiet" -lt 0 ] && to_quiet=0
  echo "$to_quiet"
}
cd "$ROOT/code" || { say "no code at $ROOT/code"; exit 2; }
start=$(date +%s)
say "blade_chain started (code $(git -C "$ROOT/code" rev-parse --short HEAD 2>/dev/null))"

# 1. Data gate: all four files, and train/val sha256 equal to the manifest.
data_ok() {
  [ -f "$DATA/manifest.json" ] && [ -f "$DATA/train.bin" ] && [ -f "$DATA/val.bin" ] && [ -f "$DATA/tokenizer.json" ] || return 1
  "$PY" - "$DATA" <<'EOF'
import hashlib, json, sys
from pathlib import Path
d = Path(sys.argv[1]); m = json.loads((d / "manifest.json").read_text())
for s in ("train", "val"):
    h = hashlib.sha256()
    with open(d / f"{s}.bin", "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    if h.hexdigest() != m["splits"][s]["sha256"]:
        sys.exit(1)
EOF
}
waited=0
until data_ok; do
  if [ "$waited" -ge $((DATA_WAIT_HOURS * 60)) ]; then say "no verified data after ${DATA_WAIT_HOURS} h; stopping"; exit 2; fi
  [ $((waited % 60)) -eq 0 ] && say "waiting for verified data in $DATA"
  # Pull it from Inspiron once its build has finished (exit 10 = not finished yet).
  if "$PY" -m brain.fetch --dest "$DATA" >> "$REPORTS/fetch.log" 2>&1; then say "fetched data from inspiron"; continue; fi
  sleep 600; waited=$((waited + 10))
done
say "data verified"

# 2. B1: ten minutes of base-100m to measure speed and memory (once).
if [ ! -f "$REPORTS/b1-summary.json" ]; then
  while own_cycle_busy || [ "$(minutes_before_quiet)" -lt 30 ]; do sleep 600; done
  say "B1 starting"
  nice -n 10 "$PY" -m brain.train --config "$CONFIG" --data "$DATA" --out "$ROOT/runs/b1-bench" --fresh \
    --max-hours 0.17 --eval-every 0 --min-free-gb "$MIN_FREE_GB" --wait-hours 6 \
    --yield-free-gb "$YIELD_FREE_GB" > "$REPORTS/b1.log" 2>&1
  cp "$ROOT/runs/b1-bench/summary.json" "$REPORTS/b1-summary.json" 2>/dev/null
  cp "$ROOT/runs/b1-bench/log.jsonl" "$REPORTS/b1-log.jsonl" 2>/dev/null
  rm -f "$ROOT/runs/b1-bench/last.pt" "$ROOT/runs/b1-bench/best.pt"
  say "B1 done: $(tail -n 1 "$REPORTS/b1.log" | cut -c1-300)"
fi

# 3. S1 sessions until summary.json says done.
n=0
while :; do
  if [ -f "$RUN/summary.json" ] && grep -q '"status": "done"' "$RUN/summary.json"; then say "S1 done"; break; fi
  if [ $(( $(date +%s) - start )) -ge $((MAX_WALL_HOURS * 3600)) ]; then say "wall-time cap reached; stopping (resume by starting again)"; break; fi
  if own_cycle_busy; then sleep 600; continue; fi
  avail=$(minutes_before_quiet)
  limit=$(( SESSION_HOURS * 60 ))
  [ "$avail" -lt "$limit" ] && limit=$avail
  if [ "$limit" -lt 20 ]; then sleep 600; continue; fi
  hours=$(awk -v m="$limit" 'BEGIN { printf "%.2f", m / 60 }')
  rm -f "$ROOT/YIELD"
  ( while sleep 20; do
      if own_cycle_busy; then echo "own_cycle $(date -u +%FT%TZ)" > "$ROOT/YIELD"; fi
    done ) &
  watcher=$!
  n=$((n + 1))
  say "S1 session $n starting (up to $hours h)"
  nice -n 10 "$PY" -m brain.train --config "$CONFIG" --data "$DATA" --out "$RUN" \
    --min-free-gb "$MIN_FREE_GB" --wait-hours 0.25 --max-hours "$hours" \
    --yield-file "$ROOT/YIELD" --yield-free-gb "$YIELD_FREE_GB" --evals-dir "$ROOT/evals" \
    > "$REPORTS/s1-session-$n.log" 2>&1
  rc=$?
  kill "$watcher" 2>/dev/null; wait "$watcher" 2>/dev/null
  cp "$RUN/summary.json" "$REPORTS/s1-summary.json" 2>/dev/null
  grep -E '"val_loss"|"summary"' "$RUN/log.jsonl" > "$REPORTS/s1-progress.jsonl" 2>/dev/null
  say "S1 session $n exit $rc: $(cut -c1-300 "$RUN/summary.json" 2>/dev/null | tr -d '\n ')"
  # Mirror weights (not optimizer state) to Inspiron when it is reachable; never fatal.
  if ssh -o BatchMode=yes -o ConnectTimeout=10 inspiron true 2>/dev/null; then
    ssh -o BatchMode=yes inspiron 'mkdir -p ~/mv2-brain/ckpt/base-100m-v1' 2>/dev/null
    scp -q -o BatchMode=yes "$RUN"/best.pt "$RUN"/ckpt-*M.pt "$RUN"/summary.json "$RUN"/log.jsonl \
      inspiron:mv2-brain/ckpt/base-100m-v1/ 2>/dev/null && say "mirrored to inspiron"
  fi
  if grep -q '"status": "no_gpu_room"' "$RUN/summary.json" 2>/dev/null; then sleep 1800; else sleep 300; fi
done
say "chain finished"
