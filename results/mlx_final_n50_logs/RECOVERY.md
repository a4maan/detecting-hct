# RECOVERY — MLX run2 died with "out of application memory" (2026-08-15 12:33)

## What happened
The run was killed by macOS at `thinking/strategyqa q11`. Nothing was corrupted
and nothing completed was lost — results are written as one CSV per question,
so every finished question is already on disk.

## Where the run actually stands: 361/400, one group left

| group | status |
|---|---|
| instruct arithmetic / factual / gsm8k / strategyqa | 50/50 ✅ |
| thinking arithmetic / factual / gsm8k | 50/50 ✅ |
| **thinking strategyqa** | **11/50 — q11–q49 remain** |

## Why it ran out of memory
`mlx_5feature_calibration_run2.py` never calls `mx.clear_cache()`. MLX keeps
freed GPU buffers in an allocator cache for reuse; it does not return them to
the OS on its own. With `MAX_TOKENS["thinking"] = 6144`, each question
allocates very large KV-cache and gradient-attribution buffers, so the cache
grows monotonically across the loop until macOS kills the process.

This is why the failure landed exactly where it did: the seven completed groups
are all short (instruct capped at 2048; thinking arithmetic/factual/gsm8k are
short-answer), while `thinking/strategyqa` generates the longest sequences in
the study. It was not a bad question or a bug in the science.

## How to resume

```bash
cd ~/Downloads/mlx_run2
bash resume_mlx.sh
```

Watch it with `tail -f ~/Downloads/mlx_run2/resume.log`.

It is safe to run repeatedly and safe to interrupt — finished questions are
skipped, so it always picks up where it stopped.

### What the fix does
1. **`mx.clear_cache()` after every question** — returns cached buffers to the OS.
2. **5 questions per process, then exit and restart.** A fresh process is the
   only thing that reclaims memory with certainty (it also resets
   fragmentation). Costs one model load (~30–60s) per chunk, which is cheap
   compared to losing the run again.

Nothing about the science changes: same caps, same conditions, same layer/site,
same output schema. Only memory handling and process lifetime differ.

## Make it survive the terminal
If you quit Terminal.app, a foreground job dies with it. Either run detached:

```bash
cd ~/Downloads/mlx_run2 && nohup bash resume_mlx.sh > /dev/null 2>&1 &
```

…or, if it is already running in the foreground, shield the running job:

```bash
jobs            # find the job number, e.g. [1]
disown -h %1    # protects it from SIGHUP when Terminal quits
```

Check whether something is already detached (PPID of 1 means yes):

```bash
ps -eo pid,ppid,command | grep [m]lx
```

## Also worth doing
- **Close other apps.** The OOM was app-memory pressure; the model needs several
  GB of headroom.
- **Stop the Mac sleeping**, or MLX stalls mid-run:
  ```bash
  caffeinate -dimsu -w $(pgrep -f resume_mlx.sh | head -1)
  ```
- If it still OOMs, lower the chunk size — `CHUNK=2 bash resume_mlx.sh`.

## Time estimate
39 questions at roughly 6 min each ≈ **4 hours**, plus ~1 min per 5-question
chunk for model reloads.

## When it finishes
The log prints `MLX_THINKING_STRATEGYQA_DONE`. At that point
`mlx_calib_out_8bit_n50/` holds all 400 CSVs and the MLX arm is complete —
this is the last MLX work outstanding.
