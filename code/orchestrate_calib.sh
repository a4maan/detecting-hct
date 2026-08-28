#!/bin/bash
# Orchestrates the full 6-feature HCDS negative-control calibration:
# phase 1 = generate paraphrases once per dataset (Instruct as paraphraser),
# phase 2 = per-question, per-(model,dataset) calibration across all 3
# prompt conditions. Checkpointed one question at a time, with automatic
# session recovery and a persistent-kernel model cache (same pattern proven
# in orchestrate.sh) so the model is only loaded once per model switch, not
# once per question.
#
# Every `colab` invocation is wrapped in the OS-level `timeout` command as a
# hard backstop -- the CLI's own --timeout flag was observed to NOT reliably
# bound wall-clock time (a --timeout 30 call once hung for 20+ minutes,
# almost certainly a network-level stall before the CLI's own timer engages),
# so bash itself must be the thing that guarantees forward progress.
set -u
export PATH="$HOME/.local/bin:$PATH"

N="$1"              # questions per dataset to run (<=50)
SESSION="ajar_mech"
SCRATCH="/tmp/claude-1000/-mnt-c-WINDOWS-system32/411a145f-c406-4198-9c2e-ed97e120a7c8/scratchpad/mech"
OUT_LOCAL="$SCRATCH/results_calib"
mkdir -p "$OUT_LOCAL"
LOG="$SCRATCH/orchestrate_calib.log"
echo "=== starting calibration orchestrate, n=$N at $(date) ===" >> "$LOG"

upload_files() {
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/mech_gradient_pipeline.py" /content/mech_gradient_pipeline.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/hcds_calibration_pipeline.py" /content/hcds_calibration_pipeline.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/calib_driver_body.py" /content/calib_driver_body.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/arithmetic_50.json" /content/arithmetic_50.json >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/factual_50.json" /content/factual_50.json >> "$LOG" 2>&1
  [ -f "$SCRATCH/arithmetic_50_paraphrases.json" ] && timeout 120 colab upload -s "$SESSION" "$SCRATCH/arithmetic_50_paraphrases.json" /content/arithmetic_50_paraphrases.json >> "$LOG" 2>&1
  [ -f "$SCRATCH/factual_50_paraphrases.json" ] && timeout 120 colab upload -s "$SESSION" "$SCRATCH/factual_50_paraphrases.json" /content/factual_50_paraphrases.json >> "$LOG" 2>&1
  return 0
}

ensure_session() {
  if ! (printf 'print("ping")\n' | timeout 60 colab exec -s "$SESSION" --timeout 30 > /tmp/_ping.out 2>&1) || ! grep -q ping /tmp/_ping.out; then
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

gen_paraphrases() {
  local dataset="$1" dfile="$2" pfile_remote="$3" pfile_local="$4"
  for attempt in 1 2 3; do
    ensure_session
    printf 'MODE="paraphrase"\nDATASET_FILE="%s"\nPARAPHRASE_FILE="%s"\nK_PARAPHRASES=2\n' "$dfile" "$pfile_remote" | timeout 60 colab exec -s "$SESSION" --timeout 30 >> "$LOG" 2>&1
    timeout 1860 colab exec -s "$SESSION" -f "$SCRATCH/calib_driver_body.py" --timeout 1800 >> "$LOG" 2>&1
    timeout 120 colab download -s "$SESSION" "$pfile_remote" "$pfile_local" >> "$LOG" 2>&1
    if [ -f "$pfile_local" ]; then
      echo "[$(date)] paraphrases for $dataset OK (attempt $attempt)" >> "$LOG"
      return 0
    fi
    echo "[$(date)] paraphrase gen for $dataset attempt $attempt failed, retrying" >> "$LOG"
  done
  echo "[$(date)] paraphrase gen for $dataset FAILED PERMANENTLY" >> "$LOG"
  return 1
}

run_one_question() {
  local model="$1" dataset="$2" dfile="$3" pfile_remote="$4" qi="$5"
  local local_csv="$OUT_LOCAL/calib_${model}_${dataset}_q${qi}.csv"
  for attempt in 1 2 3; do
    ensure_session
    printf 'MODE="calibrate"\nMODEL_KEY="%s"\nDATASET_KEY="%s"\nDATASET_FILE="%s"\nPARAPHRASE_FILE="%s"\nQI=%s\nLAYER_IDX=18\nSITE="residual"\nMAX_NEW_TOKENS=1024\nOUT_DIR="/content/out_calib"\n' \
      "$model" "$dataset" "$dfile" "$pfile_remote" "$qi" | timeout 60 colab exec -s "$SESSION" --timeout 30 >> "$LOG" 2>&1
    timeout 960 colab exec -s "$SESSION" -f "$SCRATCH/calib_driver_body.py" --timeout 900 >> "$LOG" 2>&1
    rm -f "$local_csv"
    timeout 120 colab download -s "$SESSION" "/content/out_calib/calib_${model}_${dataset}_q${qi}.csv" "$local_csv" >> "$LOG" 2>&1
    if [ -f "$local_csv" ]; then
      echo "[$(date)] $model/$dataset q${qi} OK (attempt $attempt)" >> "$LOG"
      return 0
    fi
    echo "[$(date)] $model/$dataset q${qi} attempt $attempt produced no output, retrying" >> "$LOG"
  done
  echo "[$(date)] $model/$dataset q${qi} FAILED PERMANENTLY" >> "$LOG"
  return 1
}

ensure_session
upload_files

echo "PHASE=PARAPHRASE_START" >> "$LOG"
gen_paraphrases arithmetic /content/arithmetic_50.json /content/arithmetic_50_paraphrases.json "$SCRATCH/arithmetic_50_paraphrases.json"
gen_paraphrases factual /content/factual_50.json /content/factual_50_paraphrases.json "$SCRATCH/factual_50_paraphrases.json"
echo "PHASE=PARAPHRASE_DONE" >> "$LOG"

echo "PHASE=CALIBRATE_START n=$N" >> "$LOG"
for model in instruct thinking; do
  echo "[$(date)] restarting kernel before $model" >> "$LOG"
  ensure_session
  timeout 60 colab restart-kernel -s "$SESSION" >> "$LOG" 2>&1
  sleep 3
  upload_files
  for dataset in arithmetic factual; do
    dfile="/content/${dataset}_50.json"
    pfile="/content/${dataset}_50_paraphrases.json"
    for qi in $(seq 0 $((N - 1))); do
      run_one_question "$model" "$dataset" "$dfile" "$pfile" "$qi"
    done
  done
done
echo "PHASE=CALIBRATE_DONE" >> "$LOG"
echo "=== CALIB_ORCHESTRATE_ALL_DONE at $(date) ===" >> "$LOG"
