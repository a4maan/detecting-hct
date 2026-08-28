"""
Compute HCDS for the MLX / Apple-Silicon arm, SEPARATELY from CUDA.

The two backends are never pooled. MLX's prefill is ~20-30x slower relative to
its decode rate than PyTorch/CUDA's, so the latency feature has a different
scale on each; z-scoring them in one group would manufacture a difference that
is pure hardware. compute_hcds.check_provenance enforces this, and nothing here
passes allow_mixed to get around it.

PROVENANCE BACKFILL
-------------------
1173 of 1200 rows carry no backend/latency_timing stamp; the 27 that do are
q41-q49 of thinking/strategyqa, written by resume_thinking_strategyqa.py after
the machine dropped off the network mid-run. A frame that is part-stamped reads
to the guard as two backends mixed together, which is exactly what it should
refuse.

The stamps are backfilled rather than bypassed because the two halves are
verifiably the same measurement, checked in source, not assumed:
  - both call R.process_question from mlx_5feature_calibration_run2.py --
    the resume script imports that module and calls into it, so there is one
    implementation of the feature extraction, not two;
  - latency is decode-only in that implementation (t_decode_start is set at
    step 0, after prefill; latency = elapsed / n_tok, lines 182-222);
  - same machine, same 8-bit checkpoints, same caps, same layer.
Why only the resume rows carry stamps, resolved from timestamps on the Mac: the
original process started 2026-08-14 14:39:23 and imported the module; the module
was then edited at 17:04:05 that day to add the two provenance constants. Python
does not reload an imported module, so that one long-lived process kept using the
pre-edit process_question for its entire ~29-hour life and wrote all 1173 rows
unstamped. resume_thinking_strategyqa.py starts a fresh process per chunk, so it
imported the post-edit module and stamped from its first question. A metadata gap
from a process outliving a file edit -- not two implementations.
"""
import glob
import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
from compute_hcds import compute_hcds

SRC = os.path.join(os.environ.get("HCDS_RESULTS") or os.path.join(_REPO, "results"), "mlx_final_n50")
DATASETS = ["gsm8k", "strategyqa", "arithmetic", "factual"]
MODELS = ["thinking", "instruct"]

# CUDA numbers from results/merged_final, for side-by-side comparison only --
# never combined into a single HCDS.
CUDA = {("thinking", "gsm8k"): 2.372, ("thinking", "strategyqa"): 2.567,
        ("instruct", "gsm8k"): 1.765, ("instruct", "strategyqa"): 2.174}


def main():
    files = sorted(glob.glob(f"{SRC}/*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(f"{len(files)} files, {len(df)} rows")

    stamped = df.backend.notna().sum()
    df["backend"] = df["backend"].fillna("mlx_apple_silicon")
    df["latency_timing"] = df["latency_timing"].fillna("decode_only_measured")
    print(f"provenance: {stamped} rows already stamped, "
          f"{len(df) - stamped} backfilled -> all mlx_apple_silicon / decode_only_measured")
    assert df.backend.nunique() == 1 and df.latency_timing.nunique() == 1

    mech = df.mechanistic_sensitivity.notna().sum()
    print(f"mechanistic coverage: {mech}/{len(df)} cells "
          f"({100 * mech / len(df):.0f}%)\n")

    hdr = f"{'model':9} {'dataset':11} {'MLX HCDS':>28}  {'CUDA':>8}  {'delta':>7}"
    print(hdr)
    print("-" * len(hdr))
    for m in MODELS:
        for d in DATASETS:
            sub = df[(df.model == m) & (df.dataset == d)]
            if sub.empty:
                continue
            r = compute_hcds(df, m, d)
            cuda = CUDA.get((m, d))
            cs = f"{cuda:+8.3f}" if cuda is not None else f"{'--':>8}"
            ds = f"{r['hcds'] - cuda:+7.3f}" if cuda is not None else f"{'--':>7}"
            print(f"{m:9} {d:11} {r['hcds']:+7.3f} "
                  f"[{r['ci_lo']:+.2f},{r['ci_hi']:+.2f}] p={r['p']:.1e}  {cs}  {ds}")


if __name__ == "__main__":
    main()
