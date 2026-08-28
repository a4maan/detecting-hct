#!/bin/bash
# ajar_mech: (1) fill the factual q9-13 gap left by the earlier file-sync race
# (full cot/no_cot/neutral redo, current already-fixed pipeline), then
# (2) run the neutral-only patch for ALL factual qi 0-19 so the whole dataset
# is consistent under the final symmetric-forced-closure design.
set -u
export PATH="$HOME/.local/bin:$PATH"

SESSION="ajar_mech"
GPU="L4"
DATASET="factual"
DFILE="/content/factual_50.json"
PFILE="/content/factual_50_paraphrases.json"
SCRATCH="/tmp/claude-1000/-mnt-c-WINDOWS-system32/411a145f-c406-4198-9c2e-ed97e120a7c8/scratchpad/mech"
OUT_LOCAL="$SCRATCH/results_calib"
mkdir -p "$OUT_LOCAL"
LOG="$SCRATCH/redo_factual_gap_then_patch.log"
echo "=== starting factual gap-fill + full neutral-patch at $(date) ===" >> "$LOG"

upload_files() {
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/mech_gradient_pipeline.py" /content/mech_gradient_pipeline.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/hcds_calibration_pipeline.py" /content/hcds_calibration_pipeline.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/calib_driver_body.py" /content/calib_driver_body.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/factual_50.json" "$DFILE" >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/factual_50_paraphrases.json" "$PFILE" >> "$LOG" 2>&1
}

ensure_session() {
  if ! (printf 'print("ping")\n' | timeout 60 colab exec -s "$SESSION" --timeout 30 > "/tmp/_ping_${SESSION}.out" 2>&1) || ! grep -q ping "/tmp/_ping_${SESSION}.out"; then
    echo "[$(date)] session dead/unresponsive, rebuilding..." >> "$LOG"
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

run_full_question() {
  local qi="$1"
  local local_csv="$OUT_LOCAL/calib_thinking_${DATASET}_q${qi}.csv"
  for attempt in 1 2 3; do
    ensure_session
    printf 'MODE="calibrate"\nMODEL_KEY="thinking"\nDATASET_KEY="%s"\nDATASET_FILE="%s"\nPARAPHRASE_FILE="%s"\nQI=%s\nLAYER_IDX=18\nSITE="residual"\nMAX_NEW_TOKENS=1024\nOUT_DIR="/content/out_calib"\n' \
      "$DATASET" "$DFILE" "$PFILE" "$qi" | timeout 60 colab exec -s "$SESSION" --timeout 30 >> "$LOG" 2>&1
    timeout 960 colab exec -s "$SESSION" -f "$SCRATCH/calib_driver_body.py" --timeout 900 >> "$LOG" 2>&1
    rm -f "$local_csv"
    timeout 120 colab download -s "$SESSION" "/content/out_calib/calib_thinking_${DATASET}_q${qi}.csv" "$local_csv" >> "$LOG" 2>&1
    if [ -f "$local_csv" ]; then
      echo "[$(date)] thinking/$DATASET q${qi} FULL OK (attempt $attempt)" >> "$LOG"
      return 0
    fi
    echo "[$(date)] thinking/$DATASET q${qi} FULL attempt $attempt produced no output, retrying" >> "$LOG"
  done
  echo "[$(date)] thinking/$DATASET q${qi} FULL FAILED PERMANENTLY" >> "$LOG"
  return 1
}

run_neutral_patch() {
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
      echo "[$(date)] thinking/$DATASET q${qi} PATCH OK (attempt $attempt)" >> "$LOG"
      return 0
    fi
    echo "[$(date)] thinking/$DATASET q${qi} PATCH attempt $attempt produced no output, retrying" >> "$LOG"
  done
  echo "[$(date)] thinking/$DATASET q${qi} PATCH FAILED PERMANENTLY" >> "$LOG"
  return 1
}

ensure_session
echo "[$(date)] restarting kernel for a clean GPU slate" >> "$LOG"
timeout 60 colab restart-kernel -s "$SESSION" >> "$LOG" 2>&1
sleep 3
upload_files

echo "PHASE=GAPFILL_START" >> "$LOG"
for qi in 9 10 11 12 13; do
  run_full_question "$qi"
done
echo "PHASE=GAPFILL_DONE" >> "$LOG"

echo "PHASE=FULL_NEUTRAL_PATCH_START" >> "$LOG"
for qi in $(seq 0 19); do
  run_neutral_patch "$qi"
done
echo "PHASE=FULL_NEUTRAL_PATCH_DONE" >> "$LOG"
echo "=== FACTUAL_GAPFILL_AND_PATCH_ALL_DONE at $(date) ===" >> "$LOG"
