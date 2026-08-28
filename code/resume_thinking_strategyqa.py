"""
Resume the MLX 6-feature run for the ONLY group still missing:
thinking/strategyqa (q11-q49). Everything else is 50/50 and complete.

WHY THE ORIGINAL RUN DIED
-------------------------
macOS reported "out of application memory" at q11. The original
mlx_5feature_calibration_run2.py never frees MLX's Metal buffer cache: MLX
keeps freed GPU buffers in an allocator cache for reuse, and with
MAX_TOKENS["thinking"] = 6144 each question allocates very large KV-cache and
gradient-attribution buffers. Across a long loop the cache grows monotonically
until the OS kills the process. That is exactly why the run survived the seven
shorter groups (instruct = 2048 tokens, and thinking arith/factual/gsm8k are
short-answer) and only died on thinking/strategyqa, which generates the longest
sequences in the whole study.

THE FIX (two layers)
--------------------
1. mx.clear_cache() after every question -- returns cached buffers to the OS.
2. CHUNK questions per process, then exit 0. A wrapper loop restarts the
   script, and a fresh process is the only thing that reclaims memory with
   certainty (fragmentation and any allocator retention are both reset).
   Restart cost is one model load (~30-60s) per chunk, which is cheap next to
   losing the run.

Resumability is unchanged: the per-question CSV skip-if-exists check means
nothing already finished is recomputed, so this is safe to run repeatedly.
Nothing about the science changes -- same caps, same conditions, same layer.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlx.core as mx
import mlx_5feature_calibration_run2 as R
from mlx_lm import load

MODEL_KEY = "thinking"
DATASET_KEY = "strategyqa"
CHUNK = int(os.environ.get("CHUNK", "5"))
# Bound MLX's buffer cache instead of relying only on manual clearing. MLX
# caches freed buffers for reuse, but reuse only pays when shapes repeat --
# and sequence lengths here range from ~6 tokens (no-CoT) to 6144 (a full
# think block), so buffers from long generations are held without ever being
# reused. With a limit set, MLX evicts on its own and the cache plateaus
# instead of climbing until the OS kills the process.
CACHE_LIMIT_GB = float(os.environ.get("CACHE_LIMIT_GB", "3"))


def clear_cache():
    """MLX moved this between versions (mx.metal.clear_cache -> mx.clear_cache),
    so try both rather than pinning to one API."""
    for fn in (getattr(mx, "clear_cache", None),
               getattr(getattr(mx, "metal", None), "clear_cache", None)):
        if callable(fn):
            fn()
            return True
    return False


def set_cache_limit(gb):
    """Cap the buffer cache so MLX evicts automatically. Name and availability
    vary by MLX version, so probe rather than assume; returns False if this
    build has no such control, in which case per-question clear_cache() and the
    process restarts in resume_mlx.sh are the whole defence."""
    n = int(gb * 1024 ** 3)
    for holder in (mx, getattr(mx, "metal", None)):
        fn = getattr(holder, "set_cache_limit", None) if holder else None
        if callable(fn):
            try:
                fn(n)
                return True
            except Exception:
                pass
    return False


def mem_gb():
    for name in ("get_active_memory", "get_peak_memory"):
        fn = getattr(mx, name, None) or getattr(getattr(mx, "metal", None), name, None)
        if callable(fn):
            try:
                return fn() / 1e9
            except Exception:
                pass
    return float("nan")


def main():
    d = R.DATA[DATASET_KEY]
    questions, paraphrases = d["questions"], d["paraphrases"]

    todo = [qi for qi in range(len(questions))
            if not os.path.exists(os.path.join(
                R.OUT_DIR, f"mlx_calib_{MODEL_KEY}_{DATASET_KEY}_q{qi}.csv"))]
    print(f"=== {MODEL_KEY}/{DATASET_KEY}: {len(todo)} remaining overall, "
          f"doing up to {CHUNK} this process ===", flush=True)
    if not todo:
        print("MLX_THINKING_STRATEGYQA_DONE", flush=True)
        return

    print(f"cache clearing available: {clear_cache()}", flush=True)
    print(f"cache limit set: {set_cache_limit(CACHE_LIMIT_GB)} ({CACHE_LIMIT_GB} GB)", flush=True)
    model, tokenizer = load(R.MODEL_IDS[MODEL_KEY])

    for qi in todo[:CHUNK]:
        ex, paras = questions[qi], paraphrases[qi]
        out_path = os.path.join(R.OUT_DIR, f"mlx_calib_{MODEL_KEY}_{DATASET_KEY}_q{qi}.csv")
        print(f"\n[{MODEL_KEY}/{DATASET_KEY} q{qi}] {ex['question'][:60]}", flush=True)
        try:
            rows = R.process_question(
                model, tokenizer, qi, ex["question"], ex["answer"], paras,
                MODEL_KEY, DATASET_KEY, R.MAX_TOKENS[MODEL_KEY],
            )
            R.write_csv(rows, out_path)
            print(f"[{DATASET_KEY} q{qi}] SAVED  (mem {mem_gb():.2f} GB)", flush=True)
        except Exception:
            import traceback
            print(f"[{DATASET_KEY} q{qi}] FAILED:", flush=True)
            traceback.print_exc()
        finally:
            clear_cache()

    remaining = sum(1 for qi in range(len(questions))
                    if not os.path.exists(os.path.join(
                        R.OUT_DIR, f"mlx_calib_{MODEL_KEY}_{DATASET_KEY}_q{qi}.csv")))
    print(f"\nCHUNK_DONE -- {remaining} still remaining", flush=True)
    if remaining == 0:
        print("MLX_THINKING_STRATEGYQA_DONE", flush=True)


if __name__ == "__main__":
    main()
