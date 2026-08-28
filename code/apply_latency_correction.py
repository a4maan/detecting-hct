"""
Post-hoc correction of the prefill-contaminated latency feature.

WHAT THIS FIXES
---------------
Both calibration pipelines originally computed

    latency = elapsed / n_gen_tokens

where `elapsed` covered prefill (processing the whole prompt) PLUS decode
(generating tokens). Prefill cost is roughly constant per question -- the
prompt is the same length regardless of how much gets generated -- but
n_gen_tokens varies enormously by condition: an explicit_no_cot response
may be ~6 tokens, an explicit_cot response several hundred. Dividing a
fixed prefill cost by a small n_gen_tokens inflates short conditions'
apparent per-token latency far above the model's true decode rate, while
for long conditions it is negligible.

This matters because HCDS is a DISTANCE BETWEEN CONDITIONS. A bias that
tracks response length is therefore aligned with exactly the axis the
metric measures, rather than washing out as noise.

Z-scoring does not remove it: z-scoring re-centers and rescales each
(model, dataset) group as a whole, but preserves relative distances within
the group. If the no_cot pole is inflated relative to the cot pole, it
stays inflated after z-scoring.

It is also backend-dependent, which is why it can flip cross-backend
comparisons. Regression on the existing data estimates prefill overhead at
~0.06s (PyTorch/CUDA) vs ~1.0-1.7s (MLX/Apple Silicon) -- a real ~20-30x
hardware difference in prefill:decode speed ratio, not measurement noise.

THE CORRECTION
--------------
For each (source, model), regress total elapsed time on generated length:

    elapsed = prefill + decode_rate * n_gen_tokens

recovering `elapsed` as latency * n_gen_tokens (both columns are stored).
The intercept estimates fixed prefill cost; corrected decode-only latency is

    latency_corrected = (elapsed - prefill) / n_gen_tokens

Fit quality is reported per group; R^2 has been >0.94 on all groups so far.

SCOPE AND LIMITS -- READ BEFORE USING THESE NUMBERS
---------------------------------------------------
* This is an ESTIMATED correction, not a measurement. The pipelines have
  since been fixed to measure decode-only latency directly (commit d36f289),
  so data generated AFTER that fix needs no correction and must NOT be run
  through this script -- doing so would subtract prefill twice.
* Rows generated before and after the instrumentation fix must not be
  naively merged: one set is measured decode-only, the other is
  prefill-inclusive. Correct the old set with this script first, then
  merge, and document that the two halves differ in provenance
  (estimated vs measured).
* The regression pools all conditions within a (source, model) group. It
  assumes prefill cost is approximately constant across conditions for that
  group, which holds when prompt lengths are similar across conditions --
  true here, since conditions differ mainly in system message, not question
  length.

INPUTS / OUTPUTS
----------------
Reads raw, never modifies it. Writes corrected copies to a parallel
directory, preserving filenames, plus a fit-report CSV.

    python3 apply_latency_correction.py <raw_dir> <out_dir> [--glob PATTERN]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def fit_prefill(sub):
    """Least-squares fit of elapsed = a + b*n_tok. Returns (a, b, r2)."""
    A = np.vstack([np.ones(len(sub)), sub["n_gen_tokens"].values]).T
    coef, *_ = np.linalg.lstsq(A, sub["elapsed"].values, rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((sub["elapsed"].values - pred) ** 2))
    ss_tot = float(np.sum((sub["elapsed"].values - sub["elapsed"].mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(coef[0]), float(coef[1]), r2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--glob", default="*.csv")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.raw_dir, args.glob)))
    if not files:
        raise SystemExit(f"no files matched {args.glob} in {args.raw_dir}")

    frames = {}
    for f in files:
        df = pd.read_csv(f)
        frames[f] = df
    allrows = pd.concat(frames.values(), ignore_index=True)
    allrows["elapsed"] = allrows["latency"] * allrows["n_gen_tokens"]

    # Fit one (prefill, decode_rate) per model -- hardware/model specific.
    fits = {}
    report = []
    for model in sorted(allrows.model.unique()):
        sub = allrows[allrows.model == model]
        a, b, r2 = fit_prefill(sub)
        fits[model] = (a, b)
        report.append(dict(model=model, n_rows=len(sub), prefill_est_s=a,
                           decode_rate_s_per_tok=b, r2=r2))
        print(f"{model}: prefill={a:.4f}s decode_rate={b:.5f}s/tok R2={r2:.4f} n={len(sub)}")

    n_written = 0
    for f, df in frames.items():
        out = df.copy()
        out["latency_raw"] = out["latency"]          # keep the original value inline
        elapsed = out["latency"] * out["n_gen_tokens"]
        prefill = out["model"].map(lambda m: fits[m][0])
        corrected = (elapsed - prefill) / out["n_gen_tokens"]
        # A negative corrected latency means the fitted prefill exceeded this
        # row's whole elapsed time -- physically impossible, so the fit is a
        # poor local approximation there. Leave those NaN rather than feed a
        # nonsense negative into a distance metric.
        n_neg = int((corrected < 0).sum())
        corrected[corrected < 0] = np.nan
        out["latency"] = corrected
        out["latency_correction"] = "regression_decode_only_v1"
        out.to_csv(os.path.join(args.out_dir, os.path.basename(f)), index=False)
        n_written += 1
        if n_neg:
            print(f"  [{os.path.basename(f)}] {n_neg} row(s) went negative -> NaN")

    pd.DataFrame(report).to_csv(os.path.join(args.out_dir, "_latency_fit_report.csv"), index=False)
    print(f"\nwrote {n_written} corrected file(s) + _latency_fit_report.csv to {args.out_dir}")
    print("raw inputs were not modified")


if __name__ == "__main__":
    main()
