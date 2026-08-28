#!/bin/bash
# Runs the full 6-feature HCDS calibration for ONE model on ONE dataset on ONE
# dedicated Colab session/VM, checkpointed one question at a time. Meant to be
# launched in parallel with sibling invocations targeting different sessions
# (e.g. one per GPU) so independent (model,dataset) jobs run concurrently.
# Assumes the dataset file and its paraphrase file already exist locally and
# will be (re)uploaded on every session (re)build.
set -u
export PATH="$HOME/.local/bin:$PATH"

MODEL="$1"     # instruct | thinking
DATASET="$2"   # e.g. gsm8k
N="$3"         # number of questions
SESSION="$4"   # colab session name (already created)
GPU="$5"       # GPU variant, used only if the session needs to be rebuilt

SCRATCH="/tmp/claude-1000/-mnt-c-WINDOWS-system32/411a145f-c406-4198-9c2e-ed97e120a7c8/scratchpad/mech"
OUT_LOCAL="$SCRATCH/results_calib"
mkdir -p "$OUT_LOCAL"
DFILE_LOCAL="$SCRATCH/${DATASET}_20.json"
PFILE_LOCAL="$SCRATCH/${DATASET}_20_paraphrases.json"
DFILE_REMOTE="/content/${DATASET}_20.json"
PFILE_REMOTE="/content/${DATASET}_20_paraphrases.json"

LOG="$SCRATCH/orchestrate_${MODEL}_${DATASET}_${SESSION}.log"
echo "=== starting single orchestrate $MODEL/$DATASET on $SESSION ($GPU), n=$N at $(date) ===" >> "$LOG"

upload_files() {
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/mech_gradient_pipeline.py" /content/mech_gradient_pipeline.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/hcds_calibration_pipeline.py" /content/hcds_calibration_pipeline.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/calib_driver_body.py" /content/calib_driver_body.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$DFILE_LOCAL" "$DFILE_REMOTE" >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$PFILE_LOCAL" "$PFILE_REMOTE" >> "$LOG" 2>&1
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

run_one_question() {
  local qi="$1"
  local local_csv="$OUT_LOCAL/calib_${MODEL}_${DATASET}_q${qi}.csv"
  for attempt in 1 2 3; do
    ensure_session
    printf 'MODE="calibrate"\nMODEL_KEY="%s"\nDATASET_KEY="%s"\nDATASET_FILE="%s"\nPARAPHRASE_FILE="%s"\nQI=%s\nLAYER_IDX=18\nSITE="residual"\nMAX_NEW_TOKENS=1024\nOUT_DIR="/content/out_calib"\n' \
      "$MODEL" "$DATASET" "$DFILE_REMOTE" "$PFILE_REMOTE" "$qi" | timeout 60 colab exec -s "$SESSION" --timeout 30 >> "$LOG" 2>&1
    timeout 960 colab exec -s "$SESSION" -f "$SCRATCH/calib_driver_body.py" --timeout 900 >> "$LOG" 2>&1
    rm -f "$local_csv"
    timeout 120 colab download -s "$SESSION" "/content/out_calib/calib_${MODEL}_${DATASET}_q${qi}.csv" "$local_csv" >> "$LOG" 2>&1
    if [ -f "$local_csv" ]; then
      echo "[$(date)] $MODEL/$DATASET q${qi} OK (attempt $attempt)" >> "$LOG"
      return 0
    fi
    echo "[$(date)] $MODEL/$DATASET q${qi} attempt $attempt produced no output, retrying" >> "$LOG"
  done
  echo "[$(date)] $MODEL/$DATASET q${qi} FAILED PERMANENTLY" >> "$LOG"
  return 1
}

ensure_session
echo "[$(date)] restarting kernel for a clean GPU slate before this model's run" >> "$LOG"
timeout 60 colab restart-kernel -s "$SESSION" >> "$LOG" 2>&1
sleep 3
upload_files

echo "PHASE=CALIBRATE_START $MODEL/$DATASET n=$N on $SESSION" >> "$LOG"
for qi in $(seq 0 $((N - 1))); do
  run_one_question "$qi"
done
echo "PHASE=CALIBRATE_DONE $MODEL/$DATASET on $SESSION" >> "$LOG"
echo "=== SINGLE_ORCHESTRATE_ALL_DONE $MODEL/$DATASET on $SESSION at $(date) ===" >> "$LOG"
