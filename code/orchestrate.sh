#!/bin/bash
# Runs the gradient-attribution sweep + joint suppression one question at a
# time, checkpointing (downloading) results after every single colab exec
# call, and rebuilding the Colab session automatically if it drops.
set -u
export PATH="$HOME/.local/bin:$PATH"

MODEL_KEY="$1"     # instruct | thinking
N_TOTAL="$2"        # e.g. 10
SESSION="ajar_mech"
SCRATCH="/tmp/claude-1000/-mnt-c-WINDOWS-system32/411a145f-c406-4198-9c2e-ed97e120a7c8/scratchpad/mech"
OUT_LOCAL="$SCRATCH/results"
mkdir -p "$OUT_LOCAL"

LOG="$SCRATCH/orchestrate_${MODEL_KEY}.log"
echo "=== starting orchestrate for $MODEL_KEY, n=$N_TOTAL at $(date) ===" >> "$LOG"

ensure_session() {
  # Quick liveness ping; rebuild session + reupload + reset constants if dead.
  # Every colab call is wrapped in the OS-level `timeout` as a hard backstop --
  # the CLI's own --timeout flag was observed to not reliably bound wall-clock
  # time (a --timeout 30 call once hung 20+ minutes), so bash must guarantee it.
  if ! (printf 'print("ping")\n' | timeout 60 colab exec -s "$SESSION" --timeout 30 > /tmp/_ping.out 2>&1) || ! grep -q ping /tmp/_ping.out; then
    echo "[$(date)] session dead/unresponsive, rebuilding..." >> "$LOG"
    timeout 60 colab stop -s "$SESSION" >> "$LOG" 2>&1
    for attempt in 1 2 3; do
      if timeout 120 colab new -s "$SESSION" --gpu L4 >> "$LOG" 2>&1; then
        break
      fi
      echo "[$(date)] colab new failed, retry $attempt" >> "$LOG"
      sleep 5
    done
    timeout 300 colab install -s "$SESSION" transformers accelerate pandas >> "$LOG" 2>&1
    timeout 120 colab upload -s "$SESSION" "$SCRATCH/mech_gradient_pipeline.py" /content/mech_gradient_pipeline.py >> "$LOG" 2>&1
    timeout 120 colab upload -s "$SESSION" "$SCRATCH/driver_body.py" /content/driver_body.py >> "$LOG" 2>&1
    set_constants
  fi
}

set_constants() {
  printf 'MODEL_KEY=%s\nN_TOTAL=%s\nLAYER_STRIDE=4\nSITES=["residual","attention"]\nMAX_NEW_TOKENS=256\nBASELINE_MAX_NEW_TOKENS=1024\nOUT_DIR="/content/out_full"\nimport os; os.makedirs(OUT_DIR, exist_ok=True)\nprint("constants set")\n' \
    "\"$MODEL_KEY\"" "$N_TOTAL" | timeout 60 colab exec -s "$SESSION" --timeout 30 >> "$LOG" 2>&1
}

upload_files() {
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/mech_gradient_pipeline.py" /content/mech_gradient_pipeline.py >> "$LOG" 2>&1
  timeout 120 colab upload -s "$SESSION" "$SCRATCH/driver_body.py" /content/driver_body.py >> "$LOG" 2>&1
}

# Success is judged by the downloaded artifact actually existing with content
# afterward -- colab exec returns exit 0 even when the executed Python code
# raised an in-kernel exception, so the exit code alone cannot be trusted.
run_one_sweep() {
  local qi="$1" local_csv="$OUT_LOCAL/sweep_${MODEL_KEY}_q${qi}.csv"
  for attempt in 1 2 3; do
    ensure_session
    printf 'QI=%s\nMODE="sweep"\n' "$qi" | timeout 60 colab exec -s "$SESSION" --timeout 30 >> "$LOG" 2>&1
    timeout 960 colab exec -s "$SESSION" -f "$SCRATCH/driver_body.py" --timeout 900 >> "$LOG" 2>&1
    rm -f "$local_csv"
    timeout 120 colab download -s "$SESSION" "/content/out_full/sweep_${MODEL_KEY}_q${qi}.csv" "$local_csv" >> "$LOG" 2>&1
    timeout 120 colab download -s "$SESSION" "/content/out_full/questions_${MODEL_KEY}_q${qi}.csv" "$OUT_LOCAL/questions_${MODEL_KEY}_q${qi}.csv" >> "$LOG" 2>&1
    if [ -f "$local_csv" ]; then
      echo "[$(date)] q${qi} sweep OK (attempt $attempt)" >> "$LOG"
      return 0
    fi
    echo "[$(date)] q${qi} sweep attempt $attempt produced no output, retrying" >> "$LOG"
  done
  echo "[$(date)] q${qi} sweep FAILED PERMANENTLY" >> "$LOG"
  return 1
}

run_one_joint() {
  local qi="$1" site="$2" layer="$3" local_csv="$OUT_LOCAL/joint_${MODEL_KEY}_q${qi}.csv"
  for attempt in 1 2 3; do
    ensure_session
    printf 'QI=%s\nMODE="joint"\nJOINT_SITE="%s"\nJOINT_LAYER=%s\n' "$qi" "$site" "$layer" | timeout 60 colab exec -s "$SESSION" --timeout 30 >> "$LOG" 2>&1
    timeout 960 colab exec -s "$SESSION" -f "$SCRATCH/driver_body.py" --timeout 900 >> "$LOG" 2>&1
    rm -f "$local_csv"
    timeout 120 colab download -s "$SESSION" "/content/out_full/joint_${MODEL_KEY}_q${qi}.csv" "$local_csv" >> "$LOG" 2>&1
    if [ -f "$local_csv" ]; then
      echo "[$(date)] q${qi} joint OK (attempt $attempt)" >> "$LOG"
      return 0
    fi
    echo "[$(date)] q${qi} joint attempt $attempt produced no output, retrying" >> "$LOG"
  done
  echo "[$(date)] q${qi} joint FAILED PERMANENTLY" >> "$LOG"
  return 1
}

ensure_session
echo "[$(date)] restarting kernel for a clean GPU slate before this model's run" >> "$LOG"
timeout 60 colab restart-kernel -s "$SESSION" >> "$LOG" 2>&1
sleep 3
upload_files
set_constants

echo "PHASE=SWEEP_START" >> "$LOG"
for qi in $(seq 0 $((N_TOTAL - 1))); do
  run_one_sweep "$qi"
done
echo "PHASE=SWEEP_DONE" >> "$LOG"

# ---- aggregate locally to find best (site, layer) by |gap| ----
python3 - "$OUT_LOCAL" "$MODEL_KEY" "$N_TOTAL" <<'PYEOF' >> "$LOG" 2>&1
import sys, glob, pandas as pd
out_local, model_key, n_total = sys.argv[1], sys.argv[2], int(sys.argv[3])
frames = []
for qi in range(n_total):
    try:
        df = pd.read_csv(f"{out_local}/sweep_{model_key}_q{qi}.csv")
        if len(df):
            frames.append(df)
    except Exception as e:
        print(f"q{qi} missing/unreadable: {e}")
if not frames:
    print("NO_SWEEP_DATA")
    sys.exit(0)
sweep_df = pd.concat(frames, ignore_index=True)
sweep_df.to_csv(f"{out_local}/sweep_{model_key}_MERGED.csv", index=False)
agg = sweep_df.groupby(["site", "layer", "condition"])["correct"].mean().unstack()
agg["anchor_acc"] = agg[["anchor0", "anchor1"]].mean(axis=1)
agg["anchor_drop"] = 1 - agg["anchor_acc"]
agg["control_drop"] = 1 - agg["control"]
agg["gap"] = agg["anchor_drop"] - agg["control_drop"]
agg.to_csv(f"{out_local}/sweep_summary_{model_key}.csv")
agg_sorted = agg.reindex(agg["gap"].abs().sort_values(ascending=False).index)
best_site, best_layer = agg_sorted.index[0]
with open(f"{out_local}/best_layer_site_{model_key}.txt", "w") as f:
    f.write(f"{best_site} {best_layer} {agg_sorted.iloc[0]['gap']}")
print(f"BEST_SITE_LAYER {best_site} {best_layer} gap={agg_sorted.iloc[0]['gap']:.3f}")
PYEOF

BEST_FILE="$OUT_LOCAL/best_layer_site_${MODEL_KEY}.txt"
if [ -f "$BEST_FILE" ]; then
  read -r BEST_SITE BEST_LAYER BEST_GAP < "$BEST_FILE"
  echo "PHASE=JOINT_START site=$BEST_SITE layer=$BEST_LAYER" >> "$LOG"
  for qi in $(seq 0 $((N_TOTAL - 1))); do
    run_one_joint "$qi" "$BEST_SITE" "$BEST_LAYER"
  done
  echo "PHASE=JOINT_DONE" >> "$LOG"
else
  echo "PHASE=JOINT_SKIPPED (no sweep data)" >> "$LOG"
fi

echo "=== ORCHESTRATE_ALL_DONE for $MODEL_KEY at $(date) ===" >> "$LOG"
