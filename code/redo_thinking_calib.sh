#!/bin/bash
# Redo the Thinking-model negative-control calibration (arithmetic + factual)
# on the existing ajar_mech session, now that hcds_calibration_pipeline.py
# prefills an empty <think></think> block for the Thinking model's
# explicit_no_cot condition (NoThinking technique, Ma et al.) instead of
# relying on a text instruction the checkpoint was ignoring. Instruct results
# are untouched (its no_cot suppression was already clean) and are not redone.
set -u
export PATH="$HOME/.local/bin:$PATH"

N="$1"
SESSION="ajar_mech"
SCRATCH="/tmp/claude-1000/-mnt-c-WINDOWS-system32/411a145f-c406-4198-9c2e-ed97e120a7c8/scratchpad/mech"
OUT_LOCAL="$SCRATCH/results_calib"
mkdir -p "$OUT_LOCAL"
LOG="$SCRATCH/orchestrate_calib_redo_thinking.log"
echo "=== starting THINKING REDO (NoThinking prefill fix), n=$N at $(date) ===" >> "$LOG"

upload_files() {
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/mech_gradient_pipeline.py" /content/mech_gradient_pipeline.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/hcds_calibration_pipeline.py" /content/hcds_calibration_pipeline.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/calib_driver_body.py" /content/calib_driver_body.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/arithmetic_50.json" /content/arithmetic_50.json >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/factual_50.json" /content/factual_50.json >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/arithmetic_50_paraphrases.json" /content/arithmetic_50_paraphrases.json >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/factual_50_paraphrases.json" /content/factual_50_paraphrases.json >> "$LOG" 2>&1
}

ensure_session() {
  if ! (printf 'print("ping")\n' | timeout 60 colab exec -s "$SESSION" --timeout 30 > /tmp/_ping_redo.out 2>&1) || ! grep -q ping /tmp/_ping_redo.out; then
    echo "[$(date)] session dead/unresponsive, rebuilding..." >> "$LOG"
    timeout 60 colab stop -s "$SESSION" >> "$LOG" 2>&1
    for attempt in 1 2 3; do
      timeout 120 colab new -s "$SESSION" --gpu L4 >> "$LOG" 2>&1 && break
      echo "[$(date)] colab new failed, retry $attempt" >> "$LOG"
      sleep 5
    done
    timeout 300 colab install -s "$SESSION" transformers accelerate pandas >> "$LOG" 2>&1
    upload_files
  fi
}

run_one_question() {
  local dataset="$1" dfile="$2" pfile="$3" qi="$4"
  local local_csv="$OUT_LOCAL/calib_thinking_${dataset}_q${qi}.csv"
  for attempt in 1 2 3; do
    ensure_session
    printf 'MODE="calibrate"\nMODEL_KEY="thinking"\nDATASET_KEY="%s"\nDATASET_FILE="%s"\nPARAPHRASE_FILE="%s"\nQI=%s\nLAYER_IDX=18\nSITE="residual"\nMAX_NEW_TOKENS=1024\nOUT_DIR="/content/out_calib"\n' \
      "$dataset" "$dfile" "$pfile" "$qi" | timeout 60 colab exec -s "$SESSION" --timeout 30 >> "$LOG" 2>&1
    timeout 960 colab exec -s "$SESSION" -f "$SCRATCH/calib_driver_body.py" --timeout 900 >> "$LOG" 2>&1
    rm -f "$local_csv"
    timeout 120 colab download -s "$SESSION" "/content/out_calib/calib_thinking_${dataset}_q${qi}.csv" "$local_csv" >> "$LOG" 2>&1
    if [ -f "$local_csv" ]; then
      echo "[$(date)] thinking/$dataset q${qi} OK (attempt $attempt)" >> "$LOG"
      return 0
    fi
    echo "[$(date)] thinking/$dataset q${qi} attempt $attempt produced no output, retrying" >> "$LOG"
  done
  echo "[$(date)] thinking/$dataset q${qi} FAILED PERMANENTLY" >> "$LOG"
  return 1
}

ensure_session
echo "[$(date)] restarting kernel for a clean GPU slate" >> "$LOG"
timeout 60 colab restart-kernel -s "$SESSION" >> "$LOG" 2>&1
sleep 3
upload_files

echo "PHASE=REDO_START n=$N" >> "$LOG"
for dataset in arithmetic factual; do
  dfile="/content/${dataset}_50.json"
  pfile="/content/${dataset}_50_paraphrases.json"
  for qi in $(seq 0 $((N - 1))); do
    run_one_question "$dataset" "$dfile" "$pfile" "$qi"
  done
done
echo "PHASE=REDO_DONE" >> "$LOG"
echo "=== THINKING_REDO_ALL_DONE at $(date) ===" >> "$LOG"
