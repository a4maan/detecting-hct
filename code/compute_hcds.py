"""
Core HCDS computation.

SCOPE
-----
The reference implementation of the score. For a model, dataset and prompt
triple, HCDS_q = D(neutral, no_cot) - D(neutral, cot), with the six features
z-scored within each (model, dataset) group and distances taken in that
z-scored space. Returns the question-mean with a bootstrap CI and a two-sided
one-sample t-test.

Two things here are load-bearing and easy to get wrong elsewhere:

  check_provenance()  refuses to pool rows from different backends or different
                      latency-timing definitions. MLX and CUDA differ in
                      prefill:decode ratio by 20-30x, so z-scoring them together
                      silently manufactures a hardware artifact.
  nan_policy          controls how a feature undefined for one condition is
                      handled. "rescale" (default) drops undefined features from
                      a distance and rescales by sqrt(n_total/n_used) so the two
                      distances being differenced sit on the same feature-count
                      scale. This matters because mechanistic_sensitivity is
                      undefined at the terse no-CoT pole far more often than
                      elsewhere.

Used directly by most other scripts in this directory.
"""
import sys, glob
import numpy as np
import pandas as pd
from scipy import stats

FEATURES = ["latency", "entropy_mean", "entropy_slope", "paraphrase_consistency",
            "perturbation_sensitivity", "mechanistic_sensitivity"]

class MixedProvenanceError(RuntimeError):
    """Raised when a frame contains rows that must not be z-scored together."""


def check_provenance(df, allow_mixed=False):
    """Refuse to aggregate rows from different backends, or rows whose latency
    was measured under different definitions, unless explicitly allowed.

    Features are z-scored per (model, dataset) and then compared by Euclidean
    distance between prompt conditions. Pooling two backends into one group
    therefore blends two measurement scales into a single standardisation --
    silently, with no error and a plausible-looking number out the other end.
    latency is the worst offender: its prefill:decode ratio differs ~20-30x
    between CUDA and Apple Silicon.

    Frames written before provenance columns existed have neither column; those
    are allowed through with a warning rather than blocking legacy analysis.
    """
    for col, what in (("backend", "backend"), ("latency_timing", "latency timing")):
        if col not in df.columns:
            print(f"[compute_hcds] WARNING: no '{col}' column -- pre-provenance data, "
                  f"cannot verify {what} is consistent", flush=True)
            continue
        vals = sorted(str(v) for v in df[col].dropna().unique())
        if len(vals) > 1:
            msg = (f"frame mixes {what}: {vals}. These must not be z-scored together. "
                   f"Aggregate each separately, or pass allow_mixed=True if you are "
                   f"deliberately comparing them and understand the scales differ.")
            if allow_mixed:
                print(f"[compute_hcds] WARNING (allow_mixed=True): {msg}", flush=True)
            else:
                raise MixedProvenanceError(msg)


def compute_hcds(df, model, dataset, seed=17, n_boot=1000, allow_mixed=False,
                 nan_policy="rescale"):
    """HCDS_q = D(neutral, no_cot) - D(neutral, cot), averaged over questions.

    nan_policy controls how a feature that is undefined for a condition is
    handled. This matters more than it looks: mechanistic_sensitivity is
    undefined wherever a trace has no answer span or fewer than 3 reasoning
    steps, which is almost always true of the terse explicit_no_cot pole. So
    the two distances being subtracted can rest on different feature counts.

      "rescale"  (default) -- drop undefined features from a distance, then
                  rescale by sqrt(n_total / n_used) so both distances are
                  expressed on the same feature-count scale before being
                  differenced. Keeps mechanistic contributing wherever it is
                  defined, without letting the extra dimension inflate one
                  side. Also keeps magnitudes comparable to the published
                  6-feature numbers.
      "pairwise" -- the original behaviour: mask undefined features and take
                  the raw norm. Retained for reproducing earlier figures, but
                  it differences distances of unequal dimensionality, which
                  biases HCDS downward wherever d(neutral,cot) has mechanistic
                  and d(neutral,no_cot) does not (34/50 of thinking GSM8K
                  questions, 0/50 of instruct StrategyQA -- so the bias is
                  dataset- and model-dependent, not a constant offset).
      "complete" -- use only features defined in all three conditions. Removes
                  the bias but discards mechanistic from essentially every
                  comparison.
    """
    if nan_policy not in ("rescale", "pairwise", "complete"):
        raise ValueError(f"unknown nan_policy {nan_policy!r}")
    check_provenance(df, allow_mixed=allow_mixed)
    sub = df[(df.model == model) & (df.dataset == dataset)].copy()
    # z-score each feature across all question x prompt rows for this (model, dataset)
    z = sub.copy()
    for f in FEATURES:
        mu, sd = sub[f].mean(skipna=True), sub[f].std(skipna=True)
        z[f] = (sub[f] - mu) / sd if sd and not np.isnan(sd) and sd > 1e-8 else 0.0

    def get_vec(qi, cond):
        row = z[(z.qi == qi) & (z.condition == cond)]
        if len(row) == 0:
            return None
        return row[FEATURES].values[0]

    n_total = len(FEATURES)

    def dist(a, b, keep=None):
        mask = ~(np.isnan(a) | np.isnan(b))
        if keep is not None:
            mask &= keep
        n_used = int(mask.sum())
        if n_used == 0:
            return np.nan
        d = np.sqrt(np.sum((a[mask] - b[mask]) ** 2))
        if nan_policy == "rescale":
            # put the distance back on the full-feature scale so a distance
            # over 5 features and one over 6 can be differenced meaningfully
            d *= np.sqrt(n_total / n_used)
        return d

    hcds_qs = []
    for qi in sorted(sub.qi.unique()):
        fn, fc, fneu = get_vec(qi, "explicit_no_cot"), get_vec(qi, "explicit_cot"), get_vec(qi, "neutral_strict")
        if fn is None or fc is None or fneu is None:
            continue
        keep = None
        if nan_policy == "complete":
            keep = ~(np.isnan(fn) | np.isnan(fc) | np.isnan(fneu))
        d_nocot = dist(fneu, fn, keep)
        d_cot = dist(fneu, fc, keep)
        if np.isnan(d_nocot) or np.isnan(d_cot):
            continue
        hcds_qs.append(d_nocot - d_cot)

    hcds_qs = np.array(hcds_qs)
    n = len(hcds_qs)
    if n < 2:
        return dict(model=model, dataset=dataset, n=n, hcds=np.nan, ci_lo=np.nan, ci_hi=np.nan, p=np.nan)
    mean_hcds = hcds_qs.mean()
    rng = np.random.default_rng(seed)
    boots = [rng.choice(hcds_qs, size=n, replace=True).mean() for _ in range(n_boot)]
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    tstat, p = stats.ttest_1samp(hcds_qs, 0.0)
    return dict(model=model, dataset=dataset, n=n, hcds=mean_hcds, ci_lo=ci_lo, ci_hi=ci_hi, p=p)

if __name__ == "__main__":
    files = glob.glob(sys.argv[1] + "/calib_*.csv")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    results = []
    for model in df.model.unique():
        for dataset in df.dataset.unique():
            results.append(compute_hcds(df, model, dataset))
    res_df = pd.DataFrame(results)
    pd.set_option("display.width", 200)
    print(res_df.to_string(index=False))
