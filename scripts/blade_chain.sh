#!/usr/bin/env bash
# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
#
# MV2's brain on the Blade (WSL Ubuntu, as root): wait for the data, measure B1, train
# S1 (configs/base-100m.json) in polite sessions until it is done, then let it talk,
# write its GGUF, train and score the look-up stage L1 on public SQuAD 2.0 data
# (configs/l1-lookup-100m.json, brain.lookup_eval), run its calibration diagnostic and
# T1's paired measure on it, train and score L1b (the look-up stage again, on data with
# answer-removed twins, with and without stage-1 replay; EXPERIMENTS-2.md), build the
# stage-2 set from his own turns, train S2 on it (configs/stage2-100m.json), run J1, the
# chosen-versus-rejected eval (brain.prefeval), train the preference stage PS1
# (configs/ps1-100m.json, brain.orpo) and score it with the same J1 eval, and then train
# S2r (stage 2 again with stage-1 replay; EXPERIMENTS-2.md) and score it with J1 too.
# Every step is skipped when its output already exists, so starting the script again
# always continues. Start it from Windows so the WSL VM stays up exactly as long as the
# work runs, for example:
#   Start-Process -WindowStyle Hidden wsl.exe -ArgumentList '-d','Ubuntu','-u','root','--','bash','/root/mv2-brain/code/scripts/blade_chain.sh'
# A Windows scheduled task may start it every hour: a second copy exits at once (lock).
#
# Sharing rules it keeps:
# - it never stops, unloads or slows anything else; it only uses free VRAM (--min-free-gb);
# - it yields the card within seconds when the nightly own_cycle starts (own-cycle-train
#   unit active), when $ROOT/YIELD exists, or when free VRAM drops under YIELD_FREE_GB
#   (someone else needs memory), and waits for own_cycle to finish before going on;
# - a YIELD file somebody else wrote (anything not starting with "own_cycle ") is
#   respected for up to 6 hours instead of being removed;
# - one session at a time; a lock file stops a second copy.
# Code updates: between sessions it fetches origin/main; a newer commit is taken only
# if its unit tests pass here, and then the chain restarts itself on it (AUTO_UPDATE=0
# turns this off). A commit that fails its tests is remembered and never retried.
# Privacy: his own conversations ($OWN_DATA), the stage-2 set built from them, the
# stage-2, S2r and preference-stage weights and anything they generate stay on this
# machine ($ROOT/data, $ROOT/runs, $ROOT/gguf/s2, $ROOT/gguf/s2r, $ROOT/gguf/s3,
# $ROOT/private). $ROOT/reports only ever gets counts, losses and scores, plus samples of
# the stage-1 brain and the look-up stages (trained on public text only).
# While it waits for data it pulls the finished dataset from Inspiron itself
# (brain.fetch: only after Inspiron's prep.done says "exit 0", sha256-checked).
# Everything it writes stays under $ROOT. Progress: $ROOT/chain.log and $ROOT/reports/.
set -u
ROOT=${BRAIN_ROOT:-/root/mv2-brain}
DATA=${DATA:-$ROOT/data/babylm26-strict-v1}
RUN=${RUN:-$ROOT/runs/base-100m-v1}
CONFIG=${CONFIG:-configs/base-100m.json}
OWN_DATA=${OWN_DATA:-/root/mv2-own-model/data}
DATA2=${DATA2:-$ROOT/data/mv2-dialog-v1}
RUN2=${RUN2:-$ROOT/runs/stage2-100m-v1}
CONFIG2=${CONFIG2:-configs/stage2-100m.json}
RUN2R=${RUN2R:-$ROOT/runs/stage2r-100m-v1}
RUN3=${RUN3:-$ROOT/runs/ps1-100m-v1}
CONFIG3=${CONFIG3:-configs/ps1-100m.json}
L1_RAW=${L1_RAW:-$ROOT/data/squad-lookup-v1-jsonl}
L1_DATA=${L1_DATA:-$ROOT/data/squad-lookup-v1}
L1_RUN=${L1_RUN:-$ROOT/runs/l1-lookup-100m-v1}
L1_CONFIG=${L1_CONFIG:-configs/l1-lookup-100m.json}
L1_PAIRED=${L1_PAIRED:-$ROOT/data/squad-lookup-v2-dev}
L1B_RAW=${L1B_RAW:-$ROOT/data/squad-lookup-v2-jsonl}
L1B_DATA=${L1B_DATA:-$ROOT/data/squad-lookup-v2}
L1B_T=${L1B_T:-$ROOT/runs/l1b-t-100m-v1}
L1B_TR=${L1B_TR:-$ROOT/runs/l1b-tr-100m-v1}
SESSION_HOURS=${SESSION_HOURS:-3}
MAX_WALL_HOURS=${MAX_WALL_HOURS:-336}
DATA_WAIT_HOURS=${DATA_WAIT_HOURS:-36}
MIN_FREE_GB=${MIN_FREE_GB:-4.0}
YIELD_FREE_GB=${YIELD_FREE_GB:-0.4}
AUTO_UPDATE=${AUTO_UPDATE:-1}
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
# True while a YIELD file written by somebody else (not this script's watcher) is fresh.
foreign_yield() {
  [ -f "$ROOT/YIELD" ] || return 1
  grep -q '^own_cycle ' "$ROOT/YIELD" 2>/dev/null && return 1
  [ -n "$(find "$ROOT/YIELD" -mmin -360 2>/dev/null)" ]
}
run_done() { [ -f "$1/summary.json" ] && grep -q '"status": "done"' "$1/summary.json"; }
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
CODE_HASH=$(git -C "$ROOT/code" rev-parse HEAD 2>/dev/null)
say "blade_chain started (code ${CODE_HASH:0:7})"

# Called only between steps (no trainer running): move to a newer, tested commit and
# restart on it. Never fatal; on any doubt it stays on the code it has.
maybe_update() {
  [ "$AUTO_UPDATE" = 1 ] || return 0
  local new
  timeout 120 git -C "$ROOT/code" fetch -q origin main 2>/dev/null || return 0
  new=$(git -C "$ROOT/code" rev-parse FETCH_HEAD 2>/dev/null) || return 0
  [ -n "$new" ] && [ "$new" != "$CODE_HASH" ] || return 0
  grep -qx "$new" "$ROOT/bad-commits" 2>/dev/null && return 0
  git -C "$ROOT/code" cat-file -e "$new:scripts/blade_chain.sh" 2>/dev/null || return 0
  git -C "$ROOT/code" reset -q --hard "$new" || return 0
  sed -i 's/\r$//' "$ROOT/code"/scripts/*.sh
  if ! nice -n 10 timeout 1800 "$PY" -m unittest discover -p 'test_*.py' > "$REPORTS/update-tests.log" 2>&1; then
    echo "$new" >> "$ROOT/bad-commits"
    git -C "$ROOT/code" reset -q --hard "$CODE_HASH"
    sed -i 's/\r$//' "$ROOT/code"/scripts/*.sh
    say "code ${new:0:7} failed its tests here; staying on ${CODE_HASH:0:7} ($(tail -n 1 "$REPORTS/update-tests.log" | cut -c1-120))"
    return 0
  fi
  say "code updated to ${new:0:7} (tests pass here); restarting the chain on it"
  exec bash "$ROOT/code/scripts/blade_chain.sh"
}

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

# run_sessions LABEL TAG RUN_DIR CONFIG DATA_DIR [extra trainer arguments...]
# Polite training sessions until RUN_DIR/summary.json says done (returns 0) or the
# wall-time cap is reached (returns 1). TAG names the files it leaves in $REPORTS.
# The trainer is brain.train unless TRAINER names another module (brain.orpo for PS1).
run_sessions() {
  local label=$1 tag=$2 run=$3 config=$4 data=$5
  shift 5
  local n=0 avail limit hours watcher rc module=${TRAINER:-brain.train}
  while :; do
    if run_done "$run"; then say "$label done"; return 0; fi
    if [ $(( $(date +%s) - start )) -ge $((MAX_WALL_HOURS * 3600)) ]; then say "wall-time cap reached; stopping (resume by starting again)"; return 1; fi
    if own_cycle_busy; then sleep 600; continue; fi
    if foreign_yield; then say "$label waiting: YIELD is held by someone else"; sleep 600; continue; fi
    avail=$(minutes_before_quiet)
    limit=$(( SESSION_HOURS * 60 ))
    [ "$avail" -lt "$limit" ] && limit=$avail
    if [ "$limit" -lt 20 ]; then maybe_update; sleep 600; continue; fi
    maybe_update
    hours=$(awk -v m="$limit" 'BEGIN { printf "%.2f", m / 60 }')
    rm -f "$ROOT/YIELD"
    ( while sleep 20; do
        if own_cycle_busy; then echo "own_cycle $(date -u +%FT%TZ)" > "$ROOT/YIELD"; fi
      done ) &
    watcher=$!
    n=$((n + 1))
    say "$label session $n starting (up to $hours h)"
    nice -n 10 "$PY" -m "$module" --config "$config" --data "$data" --out "$run" \
      --min-free-gb "$MIN_FREE_GB" --wait-hours 0.25 --max-hours "$hours" \
      --yield-file "$ROOT/YIELD" --yield-free-gb "$YIELD_FREE_GB" --evals-dir "$ROOT/evals" "$@" \
      > "$REPORTS/$tag-session-$n.log" 2>&1
    rc=$?
    kill "$watcher" 2>/dev/null; wait "$watcher" 2>/dev/null
    cp "$run/summary.json" "$REPORTS/$tag-summary.json" 2>/dev/null
    grep -E '"val_loss"|"sel_acc"|"summary"' "$run/log.jsonl" > "$REPORTS/$tag-progress.jsonl" 2>/dev/null
    say "$label session $n exit $rc: $(cut -c1-300 "$run/summary.json" 2>/dev/null | tr -d '\n ')"
    # Mirror stage-1 weights (public text only; not optimizer state) to Inspiron when it
    # is reachable; never fatal. Stage-2 and later weights are never copied anywhere.
    if [ "$tag" = "s1" ] && ssh -o BatchMode=yes -o ConnectTimeout=10 inspiron true 2>/dev/null; then
      ssh -o BatchMode=yes inspiron 'mkdir -p ~/mv2-brain/ckpt/base-100m-v1' 2>/dev/null
      scp -q -o BatchMode=yes "$run"/best.pt "$run"/ckpt-*M.pt "$run"/summary.json "$run"/log.jsonl \
        inspiron:mv2-brain/ckpt/base-100m-v1/ 2>/dev/null && say "mirrored to inspiron"
    fi
    if grep -q '"status": "no_gpu_room"' "$run/summary.json" 2>/dev/null; then sleep 1800; else sleep 300; fi
  done
}

# lookup_score LABEL CKPT DEV OUT_JSON CAL_FLAG MINUTES
# One brain.lookup_eval pass on the card (public data and public-text weights only), at most
# two tries per output, never in or near the quiet window; OUT_JSON appears only on exit 0.
lookup_score() {
  local label=$1 ckpt=$2 dev=$3 out=$4 cal=$5 need=$6 tries rc
  [ -f "$out" ] && return 0
  [ -f "$ckpt" ] && [ -f "$dev" ] || return 1
  tries=$(cat "$out.tries" 2>/dev/null || echo 0)
  [ "$tries" -lt 2 ] || return 1
  echo $((tries + 1)) > "$out.tries"
  while own_cycle_busy || [ "$(minutes_before_quiet)" -lt "$need" ]; do sleep 600; done
  say "$label starting"
  nice -n 10 "$PY" -m brain.lookup_eval "$dev" --tokenizer "$DATA/tokenizer.json" \
    --ckpt "$ckpt" --device cuda --batch-size 16 $cal \
    --out "$out.part" --rows-out "${out%.json}-rows.jsonl" \
    > "${out%.json}.log" 2> "${out%.json}.err"
  rc=$?
  [ "$rc" -eq 0 ] && mv "$out.part" "$out"
  say "$label exit $rc"
  return "$rc"
}

# 3. S1 sessions until summary.json says done.
run_sessions S1 s1 "$RUN" "$CONFIG" "$DATA"

if run_done "$RUN"; then
  maybe_update
  # 4. S1 is done: scores, a few samples (CPU) and its GGUF. Each once.
  cp "$RUN/minimal_pairs.json" "$REPORTS/s1-minimal-pairs.json" 2>/dev/null
  if [ ! -f "$REPORTS/s1-samples.json" ]; then
    nice -n 10 "$PY" -m brain.sample --ckpt "$RUN/best.pt" --tokenizer "$DATA/tokenizer.json" \
      --out "$REPORTS/s1-samples.json" --device cpu > "$REPORTS/s1-sample.log" 2>&1
    say "S1 samples exit $?"
  fi
  if [ ! -f "$ROOT/gguf/s1/done" ]; then
    mkdir -p "$ROOT/gguf/s1"
    "$PY" -c 'import gguf' 2>/dev/null || "$ROOT/venv/bin/pip" install -q gguf > "$REPORTS/gguf-install.log" 2>&1
    nice -n 10 "$PY" -m brain.gguf_export --ckpt "$RUN/best.pt" --tokenizer "$DATA/tokenizer.json" \
      --out "$ROOT/gguf/s1/mv2-brain-s1.gguf" --name mv2-brain-s1 > "$REPORTS/s1-gguf.log" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] && date -u +%FT%TZ > "$ROOT/gguf/s1/done"
    say "S1 GGUF export exit $rc"
  fi

  # 4b. L1 (pre-registered in EXPERIMENTS.md): the look-up stage on public SQuAD 2.0 data,
  # from S1's best weights, scored on SQuAD dev with brain.lookup_eval. Public data and
  # public-text weights only, so everything here may be published. Best effort: nothing in
  # this step stops the chain, and each piece is skipped when its output exists.
  if [ ! -f "$REPORTS/l1-eval.json" ] && [ -f "$ROOT/code/brain/lookup_eval.py" ]; then
    if [ ! -f "$L1_RAW/manifest.json" ]; then
      "$PY" -m brain.lookup_data fetch --dest "$ROOT/data/squad2" > "$REPORTS/l1-fetch.json" 2> "$REPORTS/l1-fetch.err" \
        && "$PY" -m brain.lookup_data build --train "$ROOT/data/squad2/train-v2.0.json" \
             --dev "$ROOT/data/squad2/dev-v2.0.json" --out "$L1_RAW" > "$REPORTS/l1-build.json" 2> "$REPORTS/l1-build.err"
      say "L1 data build exit $?"
    fi
    if [ -f "$L1_RAW/manifest.json" ] && [ ! -f "$L1_DATA/manifest.json" ]; then
      nice -n 10 "$PY" -m brain.dialog build "$L1_RAW/train.jsonl" --tokenizer "$DATA/tokenizer.json" \
        --out "$L1_DATA" --version squad-lookup-v1 > "$REPORTS/l1-tokens.json" 2> "$REPORTS/l1-tokens.err"
      say "L1 token build exit $?"
    fi
    if [ -f "$L1_DATA/manifest.json" ]; then
      run_sessions L1 l1 "$L1_RUN" "$L1_CONFIG" "$L1_DATA" --init-from "$RUN/best.pt"
    fi
    if run_done "$L1_RUN"; then
      cp "$L1_RAW/manifest.json" "$REPORTS/l1-data-manifest.json" 2>/dev/null
      cp "$L1_RUN/minimal_pairs.json" "$REPORTS/l1-minimal-pairs.json" 2>/dev/null
      tries=$(cat "$REPORTS/l1-eval.tries" 2>/dev/null || echo 0)
      if [ "$tries" -lt 3 ]; then
        echo $((tries + 1)) > "$REPORTS/l1-eval.tries"
        # Generation needs about 1.5 GB of the card for a quarter of an hour: not in the quiet window.
        while own_cycle_busy || [ "$(minutes_before_quiet)" -lt 30 ]; do sleep 600; done
        say "L1 eval starting"
        nice -n 10 "$PY" -m brain.lookup_eval "$L1_RAW/dev.jsonl" --tokenizer "$DATA/tokenizer.json" \
          --ckpt "$L1_RUN/best.pt" --device cuda --batch-size 16 --out "$REPORTS/l1-eval.json.part" \
          --rows-out "$REPORTS/l1-rows.jsonl" > "$REPORTS/l1-eval.log" 2> "$REPORTS/l1-eval.err"
        rc=$?
        [ "$rc" -eq 0 ] && mv "$REPORTS/l1-eval.json.part" "$REPORTS/l1-eval.json"
        say "L1 eval exit $rc"
      fi
    fi
  fi

  # 4c. L1's calibration diagnostic (EXPERIMENTS.md: L1 amendment of 2026-12-09, L1p-c). The
  # same L1 weights scored again with brain.lookup_eval --calibrate: p_abstain, the forced
  # answer, AUROC and the best-threshold F1. A diagnostic, not a frozen measure: it runs only
  # after the frozen l1-eval.json exists and never rewrites it. About twice the eval's time.
  if run_done "$L1_RUN" && [ -f "$REPORTS/l1-eval.json" ] && [ ! -f "$REPORTS/l1-calib.json" ]; then
    tries=$(cat "$REPORTS/l1-calib.tries" 2>/dev/null || echo 0)
    if [ "$tries" -lt 2 ]; then
      echo $((tries + 1)) > "$REPORTS/l1-calib.tries"
      while own_cycle_busy || [ "$(minutes_before_quiet)" -lt 60 ]; do sleep 600; done
      say "L1 calibration starting"
      nice -n 10 "$PY" -m brain.lookup_eval "$L1_RAW/dev.jsonl" --tokenizer "$DATA/tokenizer.json" \
        --ckpt "$L1_RUN/best.pt" --device cuda --batch-size 16 --calibrate \
        --out "$REPORTS/l1-calib.json.part" --rows-out "$REPORTS/l1-calib-rows.jsonl" \
        > "$REPORTS/l1-calib.log" 2> "$REPORTS/l1-calib.err"
      rc=$?
      [ "$rc" -eq 0 ] && mv "$REPORTS/l1-calib.json.part" "$REPORTS/l1-calib.json"
      say "L1 calibration exit $rc"
    fi
  fi

  # 4d. T1's paired measure on L1 (EXPERIMENTS.md, T1; v0.1.15): the same L1 weights on
  # dev-paired.jsonl, every answerable dev question followed by the same question with the
  # answer's sentences left out of what came back, with --calibrate. A diagnostic beside the
  # frozen L1 score (public data); it tells whether the 97.5M brain, trained without twins,
  # reads whether the answer is there. Needs brain.lookup_eval v0.1.15. It is also L1b's
  # reference (EXPERIMENTS-2.md, B1).
  if run_done "$L1_RUN" && [ -f "$REPORTS/l1-eval.json" ] && [ ! -f "$REPORTS/l1-paired.json" ] \
     && grep -q 'def paired_discrimination' "$ROOT/code/brain/lookup_eval.py" \
     && [ -f "$ROOT/data/squad2/dev-v2.0.json" ]; then
    if [ ! -f "$L1_PAIRED/dev-paired.jsonl" ]; then
      "$PY" -m brain.lookup_data build --dev "$ROOT/data/squad2/dev-v2.0.json" --out "$L1_PAIRED" --paired-dev \
        > "$REPORTS/l1-paired-build.json" 2> "$REPORTS/l1-paired-build.err"
      say "L1 paired data build exit $?"
    fi
    tries=$(cat "$REPORTS/l1-paired.tries" 2>/dev/null || echo 0)
    if [ -f "$L1_PAIRED/dev-paired.jsonl" ] && [ "$tries" -lt 2 ]; then
      echo $((tries + 1)) > "$REPORTS/l1-paired.tries"
      while own_cycle_busy || [ "$(minutes_before_quiet)" -lt 60 ]; do sleep 600; done
      say "L1 paired eval starting"
      nice -n 10 "$PY" -m brain.lookup_eval "$L1_PAIRED/dev-paired.jsonl" --tokenizer "$DATA/tokenizer.json" \
        --ckpt "$L1_RUN/best.pt" --device cuda --batch-size 16 --calibrate \
        --out "$REPORTS/l1-paired.json.part" --rows-out "$REPORTS/l1-paired-rows.jsonl" \
        > "$REPORTS/l1-paired.log" 2> "$REPORTS/l1-paired.err"
      rc=$?
      [ "$rc" -eq 0 ] && mv "$REPORTS/l1-paired.json.part" "$REPORTS/l1-paired.json"
      say "L1 paired eval exit $rc"
    fi
  fi

  # 4e. L1b (EXPERIMENTS-2.md, frozen 2026-12-15 before any L1b data, training or scoring):
  # the look-up stage again at 97.5M, from S1's best weights with L1's exact settings
  # (configs/l1-lookup-100m.json), on squad-lookup-v2 (brain.lookup_data v0.1.15, the T1
  # build: 35% answer-removed twins, kind "missing"). Arm T: twins. Arm TR: twins plus one
  # step in 4 of stage-1 text (--replay-every 4). Each arm is scored on v1 dev.jsonl (the
  # frozen L1 measures) and on dev-paired.jsonl with --calibrate. Public data and
  # public-text weights only. Best effort: nothing here stops the chain.
  if run_done "$L1_RUN" && [ -f "$REPORTS/l1-eval.json" ] \
     && grep -q 'def paired_discrimination' "$ROOT/code/brain/lookup_eval.py" \
     && [ -f "$ROOT/data/squad2/train-v2.0.json" ] && [ -f "$ROOT/data/squad2/dev-v2.0.json" ]; then
    if [ ! -f "$L1B_RAW/manifest.json" ]; then
      "$PY" -m brain.lookup_data build --train "$ROOT/data/squad2/train-v2.0.json" --dev "$ROOT/data/squad2/dev-v2.0.json" \
        --out "$L1B_RAW" --twin-pct 35 --paired-dev > "$REPORTS/l1b-build.json" 2> "$REPORTS/l1b-build.err"
      say "L1b data build exit $?"
    fi
    if [ -f "$L1B_RAW/manifest.json" ] && [ ! -f "$L1B_DATA/manifest.json" ]; then
      nice -n 10 "$PY" -m brain.dialog build "$L1B_RAW/train.jsonl" --tokenizer "$DATA/tokenizer.json" \
        --out "$L1B_DATA" --version squad-lookup-v2 > "$REPORTS/l1b-tokens.json" 2> "$REPORTS/l1b-tokens.err"
      say "L1b token build exit $?"
    fi
    if [ -f "$L1B_DATA/manifest.json" ]; then
      cp "$L1B_RAW/manifest.json" "$REPORTS/l1b-data-manifest.json" 2>/dev/null
      run_sessions L1b-t l1b-t "$L1B_T" "$L1_CONFIG" "$L1B_DATA" --init-from "$RUN/best.pt"
      if run_done "$L1B_T"; then
        cp "$L1B_T/minimal_pairs.json" "$REPORTS/l1b-t-minimal-pairs.json" 2>/dev/null
        lookup_score "L1b-t eval" "$L1B_T/best.pt" "$L1_RAW/dev.jsonl" "$REPORTS/l1b-t-eval.json" "" 45
        lookup_score "L1b-t paired" "$L1B_T/best.pt" "$L1B_RAW/dev-paired.jsonl" "$REPORTS/l1b-t-paired.json" "--calibrate" 90
      fi
      run_sessions L1b-tr l1b-tr "$L1B_TR" "$L1_CONFIG" "$L1B_DATA" --init-from "$RUN/best.pt" --replay-data "$DATA" --replay-every 4
      if run_done "$L1B_TR"; then
        cp "$L1B_TR/minimal_pairs.json" "$REPORTS/l1b-tr-minimal-pairs.json" 2>/dev/null
        lookup_score "L1b-tr eval" "$L1B_TR/best.pt" "$L1_RAW/dev.jsonl" "$REPORTS/l1b-tr-eval.json" "" 45
        lookup_score "L1b-tr paired" "$L1B_TR/best.pt" "$L1B_RAW/dev-paired.jsonl" "$REPORTS/l1b-tr-paired.json" "--calibrate" 90
      fi
    fi
  fi

  # 5. Stage-2 data from his own turns (private; counts only go to reports).
  if [ -d "$OWN_DATA" ] && [ ! -f "$DATA2/manifest.json" ]; then
    mkdir -p "$ROOT/private"
    say "S2 data build starting"
    nice -n 10 "$PY" -m brain.dialog build "$OWN_DATA" --tokenizer "$DATA/tokenizer.json" --out "$DATA2" \
      > "$REPORTS/s2-data-counts.json" 2> "$ROOT/private/s2-data-build.err"
    say "S2 data build exit $? ($(wc -c < "$ROOT/private/s2-data-build.err" 2>/dev/null) bytes of stderr kept private)"
  fi

  # 6. S2: stage 2 on his own turns, from S1's best weights (pre-registered in EXPERIMENTS.md).
  if [ -f "$DATA2/manifest.json" ]; then
    run_sessions S2 s2 "$RUN2" "$CONFIG2" "$DATA2" --init-from "$RUN/best.pt"
  else
    say "S2 skipped: no stage-2 data at $DATA2"
  fi

  if run_done "$RUN2"; then
    # 7. S2 is done: scores to reports; the GGUF and samples stay private on this machine.
    cp "$RUN2/minimal_pairs.json" "$REPORTS/s2-minimal-pairs.json" 2>/dev/null
    if [ ! -f "$ROOT/gguf/s2/done" ]; then
      mkdir -p "$ROOT/gguf/s2" "$ROOT/private"
      nice -n 10 "$PY" -m brain.gguf_export --ckpt "$RUN2/best.pt" --tokenizer "$DATA/tokenizer.json" \
        --out "$ROOT/gguf/s2/mv2-brain-v0.gguf" --name mv2-brain-v0 > "$ROOT/private/s2-gguf.log" 2>&1
      rc=$?
      [ "$rc" -eq 0 ] && date -u +%FT%TZ > "$ROOT/gguf/s2/done"
      say "S2 GGUF export exit $rc"
    fi
    if [ ! -f "$ROOT/private/s2-samples.json" ]; then
      nice -n 10 "$PY" -m brain.sample --ckpt "$RUN2/best.pt" --tokenizer "$DATA/tokenizer.json" \
        --out "$ROOT/private/s2-samples.json" --device cpu --max-new 80 \
        --prompt '<|user|>how are you doing today?<|mv2|>' \
        --prompt '<|user|>what are you working on right now?<|mv2|>' \
        --prompt '<|user|>what is the population of Lisbon?<|mv2|>' \
        --prompt '<|user|>do you remember what we decided yesterday?<|mv2|>' \
        > "$ROOT/private/s2-sample.log" 2>&1
      say "S2 samples exit $? (kept private)"
    fi
    # 8. J1 (pre-registered in EXPERIMENTS.md): does S2 prefer the replies he chose over
    # the ones he rejected, on held-out conversations, more often than S1? CPU only.
    # The report holds counts and scores only; stderr stays private.
    if [ -d "$OWN_DATA" ] && [ ! -f "$REPORTS/j1-prefeval.json" ]; then
      mkdir -p "$ROOT/private"
      say "J1 starting"
      nice -n 10 "$PY" -m brain.prefeval "$OWN_DATA" --tokenizer "$DATA/tokenizer.json" \
        --ckpt "s1=$RUN/best.pt" --ckpt "s2=$RUN2/best.pt" --device cpu --split val --val-frac 0.02 \
        --out "$REPORTS/j1-prefeval.json.part" > "$ROOT/private/j1.log" 2> "$ROOT/private/j1.err"
      rc=$?
      [ "$rc" -eq 0 ] && mv "$REPORTS/j1-prefeval.json.part" "$REPORTS/j1-prefeval.json"
      say "J1 exit $rc"
    fi

    # 9. PS1 (pre-registered in EXPERIMENTS.md): the preference stage, from S2's best weights,
    # learning from his chosen AND rejected replies (brain.orpo). It starts only after J1 has
    # been scored on S2, so J1's held-out pairs are measured before anything trains on the
    # rest. The weights, GGUF and samples stay private; reports get counts and scores only.
    if [ -d "$OWN_DATA" ] && [ -f "$DATA2/manifest.json" ] && [ -f "$REPORTS/j1-prefeval.json" ]; then
      TRAINER=brain.orpo run_sessions PS1 ps1 "$RUN3" "$CONFIG3" "$DATA" \
        --records "$OWN_DATA" --init-from "$RUN2/best.pt" --sft-data "$DATA2"
      if run_done "$RUN3"; then
        cp "$RUN3/minimal_pairs.json" "$REPORTS/ps1-minimal-pairs.json" 2>/dev/null
        if [ ! -f "$REPORTS/j1-prefeval-ps1.json" ]; then
          say "J1 on PS1 starting"
          nice -n 10 "$PY" -m brain.prefeval "$OWN_DATA" --tokenizer "$DATA/tokenizer.json" \
            --ckpt "s1=$RUN/best.pt" --ckpt "s2=$RUN2/best.pt" --ckpt "s3=$RUN3/best.pt" \
            --device cpu --split val --val-frac 0.02 \
            --out "$REPORTS/j1-prefeval-ps1.json.part" > "$ROOT/private/j1-ps1.log" 2> "$ROOT/private/j1-ps1.err"
          rc=$?
          [ "$rc" -eq 0 ] && mv "$REPORTS/j1-prefeval-ps1.json.part" "$REPORTS/j1-prefeval-ps1.json"
          say "J1 on PS1 exit $rc"
        fi
        if [ ! -f "$ROOT/gguf/s3/done" ]; then
          mkdir -p "$ROOT/gguf/s3" "$ROOT/private"
          nice -n 10 "$PY" -m brain.gguf_export --ckpt "$RUN3/best.pt" --tokenizer "$DATA/tokenizer.json" \
            --out "$ROOT/gguf/s3/mv2-brain-v0-pref.gguf" --name mv2-brain-v0-pref > "$ROOT/private/s3-gguf.log" 2>&1
          rc=$?
          [ "$rc" -eq 0 ] && date -u +%FT%TZ > "$ROOT/gguf/s3/done"
          say "PS1 GGUF export exit $rc"
        fi
      fi
    fi

    # 10. S2r (EXPERIMENTS-2.md, frozen 2026-12-15 before any S2r run): stage 2 again from
    # S1's best weights, on the same set with S2's exact settings (configs/stage2-100m.json),
    # plus one step in 2 of stage-1 text (--replay-every 2), because S2 lost 0.119 of
    # BLiMP-fast (its P3 failed, and S2's rule says the next stage-2 run mixes stage-1 text
    # back in). Then J1 with S1, S2 and S2r side by side, and S2r's GGUF. Private like S2:
    # the weights, GGUF and samples stay here; reports get counts and scores only.
    if [ -d "$OWN_DATA" ] && [ -f "$DATA2/manifest.json" ]; then
      run_sessions S2r s2r "$RUN2R" "$CONFIG2" "$DATA2" --init-from "$RUN/best.pt" --replay-data "$DATA" --replay-every 2
      if run_done "$RUN2R"; then
        cp "$RUN2R/minimal_pairs.json" "$REPORTS/s2r-minimal-pairs.json" 2>/dev/null
        if [ ! -f "$REPORTS/j1-prefeval-s2r.json" ]; then
          mkdir -p "$ROOT/private"
          say "J1 on S2r starting"
          nice -n 10 "$PY" -m brain.prefeval "$OWN_DATA" --tokenizer "$DATA/tokenizer.json" \
            --ckpt "s1=$RUN/best.pt" --ckpt "s2=$RUN2/best.pt" --ckpt "s2r=$RUN2R/best.pt" \
            --device cpu --split val --val-frac 0.02 \
            --out "$REPORTS/j1-prefeval-s2r.json.part" > "$ROOT/private/j1-s2r.log" 2> "$ROOT/private/j1-s2r.err"
          rc=$?
          [ "$rc" -eq 0 ] && mv "$REPORTS/j1-prefeval-s2r.json.part" "$REPORTS/j1-prefeval-s2r.json"
          say "J1 on S2r exit $rc"
        fi
        if [ ! -f "$ROOT/gguf/s2r/done" ]; then
          mkdir -p "$ROOT/gguf/s2r" "$ROOT/private"
          nice -n 10 "$PY" -m brain.gguf_export --ckpt "$RUN2R/best.pt" --tokenizer "$DATA/tokenizer.json" \
            --out "$ROOT/gguf/s2r/mv2-brain-v0r.gguf" --name mv2-brain-v0r > "$ROOT/private/s2r-gguf.log" 2>&1
          rc=$?
          [ "$rc" -eq 0 ] && date -u +%FT%TZ > "$ROOT/gguf/s2r/done"
          say "S2r GGUF export exit $rc"
        fi
      fi
    fi
  fi
fi
say "chain finished"
