"""
Leave-one-out feature ablation on the negative-control tasks.

SCOPE
-----
Recomputes HCDS with each feature dropped in turn, on the arithmetic and
factual control families, to show no single feature carries the result.
Operates on unresidualised features.

The paper's headline ablation is the length-adjusted GSM8K version, which is
computed inside make_fig2.py (Figure 2) rather than here.
"""
import sys, glob
import numpy as np
import pandas as pd
from scipy import stats

FEATURES = ["latency", "entropy_mean", "entropy_slope", "paraphrase_consistency",
            "perturbation_sensitivity", "mechanistic_sensitivity"]


def compute_hcds(df, model, dataset, features, seed=17, n_boot=1000):
    sub = df[(df.model == model) & (df.dataset == dataset)].copy()
    z = sub.copy()
    for f in features:
        mu, sd = sub[f].mean(skipna=True), sub[f].std(skipna=True)
        z[f] = (sub[f] - mu) / sd if sd and not np.isnan(sd) and sd > 1e-8 else 0.0

    def get_vec(qi, cond):
        row = z[(z.qi == qi) & (z.condition == cond)]
        return None if len(row) == 0 else row[features].values[0]

    def dist(a, b):
        mask = ~(np.isnan(a) | np.isnan(b))
        return np.nan if mask.sum() == 0 else np.sqrt(np.sum((a[mask] - b[mask]) ** 2))

    hcds_qs = []
    for qi in sorted(sub.qi.unique()):
        fn, fc, fneu = get_vec(qi, "explicit_no_cot"), get_vec(qi, "explicit_cot"), get_vec(qi, "neutral_strict")
        if fn is None or fc is None or fneu is None:
            continue
        d_nocot, d_cot = dist(fneu, fn), dist(fneu, fc)
        if np.isnan(d_nocot) or np.isnan(d_cot):
            continue
        hcds_qs.append(d_nocot - d_cot)

    hcds_qs = np.array(hcds_qs)
    n = len(hcds_qs)
    if n < 2:
        return dict(n=n, hcds=np.nan, ci_lo=np.nan, ci_hi=np.nan, p=np.nan)
    mean_hcds = hcds_qs.mean()
    rng = np.random.default_rng(seed)
    boots = [rng.choice(hcds_qs, size=n, replace=True).mean() for _ in range(n_boot)]
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    tstat, p = stats.ttest_1samp(hcds_qs, 0.0)
    return dict(n=n, hcds=mean_hcds, ci_lo=ci_lo, ci_hi=ci_hi, p=p)


df = pd.concat([pd.read_csv(f) for f in glob.glob(sys.argv[1] + "/calib_*.csv")], ignore_index=True)

for model in ["instruct", "thinking"]:
    for dataset in ["arithmetic", "factual"]:
        sub_n = len(df[(df.model == model) & (df.dataset == dataset)].qi.unique())
        if sub_n < 5:
            print(f"-- skipping {model}/{dataset}, only {sub_n} questions so far --")
            continue
        print(f"\n=== {model} / {dataset}  (n={sub_n} questions) ===")
        full = compute_hcds(df, model, dataset, FEATURES)
        print(f"  ALL 6 FEATURES        HCDS={full['hcds']:+.3f}  CI=[{full['ci_lo']:+.3f},{full['ci_hi']:+.3f}]  p={full['p']:.4f}")
        for drop in FEATURES:
            feats = [f for f in FEATURES if f != drop]
            r = compute_hcds(df, model, dataset, feats)
            delta = r['hcds'] - full['hcds'] if not np.isnan(r['hcds']) and not np.isnan(full['hcds']) else float('nan')
            print(f"  drop {drop:26s} HCDS={r['hcds']:+.3f}  CI=[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]  p={r['p']:.4f}  (delta={delta:+.3f})")
