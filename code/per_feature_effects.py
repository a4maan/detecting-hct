"""
Per-feature effect sizes and per-pole distributions behind HCDS.

SCOPE
-----
HCDS is a distance in six-dimensional z-scored space, which tells a reader
that neutral behavior sits closer to the CoT pole but not *which* features
put it there. This script decomposes the score two ways, both computed from
the same z-scored per-question table `compute_hcds` builds.

  per-feature contrast   The one-dimensional analogue of HCDS. For feature j
                         and question q,

                             delta_j(q) = |z_neu - z_nocot| - |z_neu - z_cot|

                         measured on feature j alone. Positive means neutral
                         sits nearer the CoT pole on that feature. Averaged
                         over questions this is a per-feature effect in the
                         same units and sign convention as HCDS, with a
                         Cohen's d and a two-sided one-sample t-test.

                         These do not sum to HCDS -- Euclidean distance is not
                         additive across dimensions -- so they are a
                         decomposition of direction and reliability, not of
                         magnitude. The magnitude question is what the
                         leave-one-out ablation answers.

  per-pole means         Mean z-scored feature value under each of the three
                         prompt conditions, which is the distributional view
                         the contrast collapses.

A feature enters the contrast for a question only if it is defined at all three
poles for that question. Five features are defined almost everywhere;
mechanistic sensitivity is defined at all three poles for at most a handful of
questions per cell, so no per-feature effect is estimable for it. That is
reported rather than papered over: it is the same sparsity the ablation sees
from the other side.

No GPU. Runs in seconds.

Usage:
    python per_feature_effects.py            # all cells
    python per_feature_effects.py --latex    # emit the paper's table rows
"""
import argparse
import sys

import numpy as np
from scipy import stats

import compute_hcds as C
from hcds_utils import FEATURES, load_cuda, load_mlx
from length_residualised_hcds import residualise

CONDS = ("explicit_no_cot", "explicit_cot", "neutral_strict")
MIN_N = 10   # below this, a Cohen's d is an artifact of the sample, not an effect
SHORT = {"latency": "latency", "entropy_mean": "entropy mean",
         "entropy_slope": "entropy slope",
         "paraphrase_consistency": "paraphrase consistency",
         "perturbation_sensitivity": "perturbation sensitivity",
         "mechanistic_sensitivity": "mechanistic sensitivity"}


def zscored(df, model, dataset):
    """Reproduce compute_hcds's z-scoring: per feature, within (model, dataset)."""
    sub = df[(df.model == model) & (df.dataset == dataset)].copy()
    for f in FEATURES:
        mu, sd = sub[f].mean(skipna=True), sub[f].std(skipna=True)
        sub[f] = (sub[f] - mu) / sd if sd and not np.isnan(sd) and sd > 1e-8 else 0.0
    return sub


def per_feature(df, model, dataset):
    """Per-feature contrast and per-pole means for one cell."""
    z = zscored(df, model, dataset)
    by = {c: z[z.condition == c].set_index("qi") for c in CONDS}
    out = {}
    for f in FEATURES:
        deltas, poles = [], {c: [] for c in CONDS}
        for qi in sorted(z.qi.unique()):
            try:
                v = {c: by[c].at[qi, f] for c in CONDS}
            except KeyError:
                continue
            if any(np.isnan(x) for x in v.values()):
                continue
            deltas.append(abs(v["neutral_strict"] - v["explicit_no_cot"])
                          - abs(v["neutral_strict"] - v["explicit_cot"]))
            for c in CONDS:
                poles[c].append(v[c])
        d = np.array(deltas, dtype=float)
        # The contrast needs the feature defined at all three poles for the same
        # question. mechanistic_sensitivity almost never is, which is itself the
        # finding; reporting a d off three questions would not be.
        if len(d) < MIN_N or d.std(ddof=1) == 0:
            out[f] = dict(n=len(d), mean=np.nan, d=np.nan, p=np.nan,
                          poles={c: np.nan for c in CONDS})
            continue
        t, p = stats.ttest_1samp(d, 0.0)
        out[f] = dict(n=len(d), mean=d.mean(), d=d.mean() / d.std(ddof=1), p=p,
                      poles={c: float(np.mean(poles[c])) for c in CONDS})
    return out


def arms():
    return (("CUDA", load_cuda(), True), ("MLX", load_mlx(), False))


def report():
    for arm, raw, _mix in arms():
        adj = residualise(raw)
        for model in ("thinking", "instruct"):
            for ds in ("gsm8k", "strategyqa"):
                r = per_feature(adj, model, ds)
                print("\n" + "=" * 92)
                print(f"{arm}  {model}  {ds}   (length-adjusted, z-scored)")
                print("=" * 92)
                print(f"{'feature':<26}{'n':>4}{'contrast':>10}{'Cohen d':>10}"
                      f"{'p':>11}   {'no_cot':>8}{'cot':>8}{'neutral':>9}")
                for f in FEATURES:
                    e = r[f]
                    if np.isnan(e["mean"]):
                        why = f"(n<{MIN_N}: not estimable)"
                        print(f"{SHORT[f]:<26}{e['n']:>4}   {why}")
                        continue
                    print(f"{SHORT[f]:<26}{e['n']:>4}{e['mean']:>+10.3f}{e['d']:>+10.3f}"
                          f"{e['p']:>11.3g}   {e['poles']['explicit_no_cot']:>+8.2f}"
                          f"{e['poles']['explicit_cot']:>+8.2f}"
                          f"{e['poles']['neutral_strict']:>+9.2f}")


def fmt_p(p):
    if np.isnan(p):
        return "--"
    if p >= 0.001:
        return f"${p:.3f}$"
    e = int(np.floor(np.log10(p)))
    return f"${p/10**e:.1f}\\times10^{{{e}}}$"


def latex():
    """Rows for the main-text table: CUDA GSM8K, both models."""
    cuda = residualise(load_cuda())
    res = {m: per_feature(cuda, m, "gsm8k") for m in ("thinking", "instruct")}
    for f in FEATURES:
        cells = []
        for m in ("thinking", "instruct"):
            e = res[m][f]
            cells += ([f"${e['mean']:+.2f}$", f"${e['d']:+.2f}$", fmt_p(e["p"])]
                      if not np.isnan(e["mean"]) else ["--", "--", "--"])
        print(f"{SHORT[f]} & " + " & ".join(cells) + r" \\")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--latex", action="store_true",
                    help="emit the main-text table rows instead of the full report")
    a = ap.parse_args()
    latex() if a.latex else report()
