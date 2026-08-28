#!/bin/bash
# Regenerates ONLY the neutral_strict condition for the Thinking model under
# the new symmetric-forced-closure design (neutral now also gets the
# NoThinking prefill, matching no_cot; cot stays natural). cot/no_cot rows
# already collected remain valid and are not touched here -- this writes a
# small single-row patch CSV per question that the caller merges locally.
set -u
export PATH="$HOME/.local/bin:$PATH"

DATASET="$1"      # arithmetic | factual | gsm8k
DFILE="$2"         # remote path to the dataset json
PFILE="$3"         # remote path to the paraphrase json
SESSION="$4"
GPU="$5"
shift 5
QIS=("$@")          # explicit list of question indices to patch

SCRATCH="/tmp/claude-1000/-mnt-c-WINDOWS-system32/411a145f-c406-4198-9c2e-ed97e120a7c8/scratchpad/mech"
OUT_LOCAL="$SCRATCH/results_calib"
mkdir -p "$OUT_LOCAL"
LOG="$SCRATCH/orchestrate_neutral_patch_${DATASET}_${SESSION}.log"
echo "=== starting neutral-only patch for thinking/$DATASET on $SESSION, qis=${QIS[*]} at $(date) ===" >> "$LOG"

upload_files() {
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/mech_gradient_pipeline.py" /content/mech_gradient_pipeline.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/hcds_calibration_pipeline.py" /content/hcds_calibration_pipeline.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/calib_driver_body.py" /content/calib_driver_body.py >> "$LOG" 2>&1
  local dfile_local="$SCRATCH/$(basename "$DFILE")"
  local pfile_local="$SCRATCH/$(basename "$PFILE")"
  [ -f "$dfile_local" ] && timeout 120 colab upload -s "$SESSION" "$dfile_local" "$DFILE" >> "$LOG" 2>&1
  [ -f "$pfile_local" ] && timeout 120 colab upload -s "$SESSION" "$pfile_local" "$PFILE" >> "$LOG" 2>&1
}

ensure_session() {
  if ! (printf 'print("ping")\n' | timeout 60 colab exec -s "$SESSION" --timeout 30 > "/tmp/_ping_${SESSION}.out" 2>&1) || ! grep -q ping "/tmp/_ping_${SESSION}.out"; then
    echo "[$(date)] session $SESSION dead/unresponsive, rebuilding..." >> "$LOG"
    timeout 60 colab stop -s "$SESSION" >> "$LOG" 2>&1
    for attempt in 1 2 3; do
      timeout 120 colab new -s "$SESSION" --gpu "$GPU" >> "$LOG" 2>&1 && break
      echo "[$(date)] colab new failed, retry $attempt" >> "$LOG"
      sleep 5
    done
    timeout 300 colab install -s "$SESSION" transformers accelerate pandas >> "$LOG" 2>&1
    upload_files
  fi
}

run_one_patch() {
  local qi="$1"
  local local_csv="$OUT_LOCAL/calib_thinking_${DATASET}_q${qi}_neutralpatch.csv"
  for attempt in 1 2 3; do
    ensure_session
    printf 'MODE="calibrate"\nMODEL_KEY="thinking"\nDATASET_KEY="%s"\nDATASET_FILE="%s"\nPARAPHRASE_FILE="%s"\nQI=%s\nLAYER_IDX=18\nSITE="residual"\nMAX_NEW_TOKENS=1024\nOUT_DIR="/content/out_calib"\nCONDITIONS_SUBSET=["neutral_strict"]\nOUT_SUFFIX="_neutralpatch"\n' \
      "$DATASET" "$DFILE" "$PFILE" "$qi" | timeout 60 colab exec -s "$SESSION" --timeout 30 >> "$LOG" 2>&1
    timeout 960 colab exec -s "$SESSION" -f "$SCRATCH/calib_driver_body.py" --timeout 900 >> "$LOG" 2>&1
    rm -f "$local_csv"
    timeout 120 colab download -s "$SESSION" "/content/out_calib/calib_thinking_${DATASET}_q${qi}_neutralpatch.csv" "$local_csv" >> "$LOG" 2>&1
    if [ -f "$local_csv" ]; then
      echo "[$(date)] thinking/$DATASET q${qi} neutral-patch OK (attempt $attempt)" >> "$LOG"
      return 0
    fi
    echo "[$(date)] thinking/$DATASET q${qi} neutral-patch attempt $attempt produced no output, retrying" >> "$LOG"
  done
  echo "[$(date)] thinking/$DATASET q${qi} neutral-patch FAILED PERMANENTLY" >> "$LOG"
  return 1
}

ensure_session
echo "[$(date)] restarting kernel for a clean GPU slate" >> "$LOG"
timeout 60 colab restart-kernel -s "$SESSION" >> "$LOG" 2>&1
sleep 3
upload_files

echo "PHASE=PATCH_START" >> "$LOG"
for qi in "${QIS[@]}"; do
  run_one_patch "$qi"
done
echo "PHASE=PATCH_DONE" >> "$LOG"
echo "=== NEUTRAL_PATCH_ALL_DONE for $DATASET on $SESSION at $(date) ===" >> "$LOG"
