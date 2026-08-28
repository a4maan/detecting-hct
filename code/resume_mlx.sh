#!/bin/bash
# Restart-until-done wrapper for the MLX thinking/strategyqa resume.
#
# Each invocation of resume_thinking_strategyqa.py does CHUNK questions then
# exits, so every chunk starts in a fresh process with fresh memory. That is
# what prevents a second "out of application memory" kill -- clearing MLX's
# cache in-process helps, but only a new process is guaranteed to reclaim
# everything (allocator retention + fragmentation).
#
# Safe to run repeatedly and safe to interrupt: completed questions are on disk
# as CSVs and are skipped on the next pass.
#
# Usage:  cd ~/Downloads/mlx_run2 && bash resume_mlx.sh
# Watch:  tail -f ~/Downloads/mlx_run2/resume.log

cd "$(dirname "$0")" || exit 1
export CHUNK="${CHUNK:-5}"
LOG=resume.log

while true; do
  python3 resume_thinking_strategyqa.py >> "$LOG" 2>&1
  rc=$?
  if grep -q "MLX_THINKING_STRATEGYQA_DONE" "$LOG"; then
    echo "$(date '+%T') ALL DONE" | tee -a "$LOG"
    break
  fi
  if [ $rc -ne 0 ]; then
    # Non-zero usually means the OS killed the process (memory) or python died.
    # Back off briefly and retry: the next process starts clean, and any
    # question that completed before the kill is already saved.
    echo "$(date '+%T') chunk exited rc=$rc -- retrying in 30s" | tee -a "$LOG"
    sleep 30
  fi
  sleep 5
done
