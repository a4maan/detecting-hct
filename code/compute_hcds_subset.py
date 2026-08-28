"""
Single-feature and feature-subset HCDS (early version).

Superseded by `sensitivity_sweep.py`, which is what the paper's
`tab:sensitivity` numbers should be checked against. This version differs in
two ways that matter: it operates on unresidualised features, where the
published subset sweep is on the length-adjusted score, and its distance
function omits the sqrt(n_total/n_used) rescaling that `compute_hcds` applies,
so subsets differing in mechanistic-feature coverage are compared on
inconsistent scales.

Kept because it is the earliest surviving form of the subset analysis and is
useful for quick single-feature checks.
"""
import sys, glob
import numpy as np
import pandas as pd
from scipy import stats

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
        return dict(model=model, dataset=dataset, n=n, hcds=np.nan, ci_lo=np.nan, ci_hi=np.nan, p=np.nan)
    mean_hcds = hcds_qs.mean()
    rng = np.random.default_rng(seed)
    boots = [rng.choice(hcds_qs, size=n, replace=True).mean() for _ in range(n_boot)]
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    tstat, p = stats.ttest_1samp(hcds_qs, 0.0)
    return dict(model=model, dataset=dataset, n=n, hcds=mean_hcds, ci_lo=ci_lo, ci_hi=ci_hi, p=p)

df = pd.concat([pd.read_csv(f) for f in glob.glob(sys.argv[1] + "/calib_*.csv")], ignore_index=True)
print("=== LATENCY-ONLY (matching paper's Appendix D negative-control check) ===")
for model in ["instruct", "thinking"]:
    for dataset in ["arithmetic", "factual"]:
        r = compute_hcds(df, model, dataset, ["latency"])
        print(f"{model:9s} {dataset:10s} n={r['n']:3d}  HCDS={r['hcds']:+.3f}  CI=[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]  p={r['p']:.4f}")
