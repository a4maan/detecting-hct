"""
Mahalanobis-distance HCDS, computed separately for each backend.

WHY
---
The published HCDS differences two Euclidean distances over six z-scored
features. Z-scoring equalises the marginal scales, so the Euclidean form is
already scale-free -- but it still assumes the six features are *independent*.
They are not. The features are all derived from the same generated response and
several are functions of how many tokens that response contains, which the paper
concedes directly ("the six features ... may be autocorrelated through output
length"). Wherever two features are correlated, Euclidean distance counts the
shared component twice, so a contrast that moves one length-driven block of
features is weighted more heavily than one that moves an independent feature.

Mahalanobis distance removes exactly that double-counting:

    D_M(a,b) = sqrt( (a-b)^T S^-1 (a-b) )

with S the feature covariance estimated within the same (model, dataset) group
used for z-scoring. Because the inputs are already z-scored, S is the feature
*correlation* matrix, which makes the comparison unusually clean:

    S = I            ->  D_M is exactly the published Euclidean HCDS
    S != I           ->  the difference is entirely attributable to correlation

So this is a decorrelation check, not a new metric with new assumptions. If the
GSM8K signal survives whitening, equal weighting was not doing the work; if it
collapses, the score was reading one correlated block.

SHRINKAGE
---------
S is estimated from ~150 rows per (model, dataset) group over 6 features, and
mechanistic_sensitivity is defined in only ~40% of cells and is exactly zero in
86-94% of those. A raw inverse is therefore not trustworthy. We shrink toward
the identity,

    S_lam = (1 - lam) * S + lam * I

which has the convenient property that lam = 1 recovers the published Euclidean
score exactly and lam = 0 is unregularised Mahalanobis. Results are reported at
the Ledoit-Wolf optimal lam and swept across lam in {0, 0.1, 0.25, 0.5, 1} so
the reader can see the whole path between the two metrics rather than one point
on it.

MISSING FEATURES
----------------
The three nan policies mirror compute_hcds exactly. Under "rescale" (default)
the distance is taken over the defined features using the corresponding
*submatrix* of S -- the marginal covariance of those features -- and then scaled
by sqrt(n_total / n_used), so a 5-feature and a 6-feature distance remain
comparable before being differenced.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
import compute_hcds as C
from length_residualised_hcds import load, residualise

F = list(C.FEATURES)
R = os.environ.get("HCDS_RESULTS") or os.path.join(_REPO, "results")
LAMBDAS = [0.0, 0.1, 0.25, 0.5, 1.0]


def ledoit_wolf_lambda(X):
    """Ledoit-Wolf optimal shrinkage intensity toward the identity.

    X is the (rows x features) z-scored matrix with incomplete rows dropped.
    Returns lam in [0, 1]; falls back to 1.0 (pure Euclidean) if there is not
    enough complete data to estimate anything.
    """
    X = X[~np.isnan(X).any(axis=1)]
    n, p = X.shape
    if n < p + 2:
        return 1.0
    X = X - X.mean(axis=0)
    S = X.T @ X / n
    mu = np.trace(S) / p
    d2 = np.sum((S - mu * np.eye(p)) ** 2) / p
    b2 = sum(np.sum((np.outer(x, x) - S) ** 2) / p for x in X) / n**2
    return float(np.clip(min(b2, d2) / d2, 0.0, 1.0)) if d2 > 1e-12 else 1.0


def compute_hcds_maha(df, model, dataset, lam=None, seed=17, n_boot=1000,
                      allow_mixed=False, nan_policy="rescale"):
    """HCDS_q = D_M(neutral, no_cot) - D_M(neutral, cot), averaged over questions.

    lam is the shrinkage intensity toward the identity. lam=None estimates it by
    Ledoit-Wolf; lam=1.0 reproduces compute_hcds.compute_hcds exactly.
    """
    if nan_policy not in ("rescale", "pairwise", "complete"):
        raise ValueError(f"unknown nan_policy {nan_policy!r}")
    C.check_provenance(df, allow_mixed=allow_mixed)
    sub = df[(df.model == model) & (df.dataset == dataset)].copy()

    z = sub.copy()
    for f in F:
        mu, sd = sub[f].mean(skipna=True), sub[f].std(skipna=True)
        z[f] = (sub[f] - mu) / sd if sd and not np.isnan(sd) and sd > 1e-8 else 0.0

    X = z[F].to_numpy(dtype=float)
    lam_used = ledoit_wolf_lambda(X) if lam is None else float(lam)

    # correlation matrix of the z-scored features; pandas skips incomplete pairs
    S = pd.DataFrame(X, columns=F).corr().to_numpy()
    S = np.nan_to_num(S, nan=0.0)
    np.fill_diagonal(S, 1.0)
    S_lam = (1.0 - lam_used) * S + lam_used * np.eye(len(F))

    n_total = len(F)
    inv_cache = {}

    def inv_for(mask):
        """Inverse of the submatrix of S_lam for the features still in play."""
        key = mask.tobytes()
        if key not in inv_cache:
            idx = np.flatnonzero(mask)
            inv_cache[key] = np.linalg.pinv(S_lam[np.ix_(idx, idx)], hermitian=True)
        return inv_cache[key]

    def get_vec(qi, cond):
        row = z[(z.qi == qi) & (z.condition == cond)]
        return None if len(row) == 0 else row[F].values[0]

    def dist(a, b, keep=None):
        mask = ~(np.isnan(a) | np.isnan(b))
        if keep is not None:
            mask &= keep
        n_used = int(mask.sum())
        if n_used == 0:
            return np.nan
        delta = (a - b)[mask]
        q = float(delta @ inv_for(mask) @ delta)
        d = np.sqrt(max(q, 0.0))  # guard against -1e-17 from pinv
        if nan_policy == "rescale":
            d *= np.sqrt(n_total / n_used)
        return d

    hcds_qs = []
    for qi in sorted(sub.qi.unique()):
        fn = get_vec(qi, "explicit_no_cot")
        fc = get_vec(qi, "explicit_cot")
        fneu = get_vec(qi, "neutral_strict")
        if fn is None or fc is None or fneu is None:
            continue
        keep = None
        if nan_policy == "complete":
            keep = ~(np.isnan(fn) | np.isnan(fc) | np.isnan(fneu))
        d_nocot, d_cot = dist(fneu, fn, keep), dist(fneu, fc, keep)
        if np.isnan(d_nocot) or np.isnan(d_cot):
            continue
        hcds_qs.append(d_nocot - d_cot)

    hcds_qs = np.array(hcds_qs)
    n = len(hcds_qs)
    base = dict(model=model, dataset=dataset, n=n, lam=lam_used,
                cond=float(np.linalg.cond(S_lam)))
    if n < 2:
        return dict(base, hcds=np.nan, ci_lo=np.nan, ci_hi=np.nan, p=np.nan)
    rng = np.random.default_rng(seed)
    boots = [rng.choice(hcds_qs, size=n, replace=True).mean() for _ in range(n_boot)]
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    _, p = stats.ttest_1samp(hcds_qs, 0.0)
    return dict(base, hcds=hcds_qs.mean(), ci_lo=ci_lo, ci_hi=ci_hi, p=p)


def _sig(p):
    return "   " if np.isnan(p) else ("***" if p < 1e-3 else "** " if p < 0.01
                                      else "*  " if p < 0.05 else "ns ")


def main():
    mlx = load(f"{R}/mlx_final_n50")
    mlx["backend"] = mlx.backend.fillna("mlx_apple_silicon")
    mlx["latency_timing"] = mlx.latency_timing.fillna("decode_only_measured")
    cuda = load(f"{R}/merged_final")
    arms = [("CUDA", cuda, True), ("MLX", mlx, False)]
    cells = [(m, d) for m in ("thinking", "instruct")
             for d in ("gsm8k", "strategyqa", "arithmetic", "factual")]
    out = []

    def emit(s=""):
        print(s, flush=True)
        out.append(s)

    emit("=" * 100)
    emit("MAHALANOBIS HCDS  --  length-residualised features, Ledoit-Wolf shrinkage")
    emit("=" * 100)
    emit(f"{'model':9} {'dataset':11} {'arm':5} {'Euclidean':>10} "
         f"{'Mahalanobis':>11} {'95% CI':>18} {'p':>9}    {'lam':>5} {'delta':>7}")
    emit("-" * 100)
    for m, d in cells:
        for arm, raw, mix in arms:
            res = residualise(raw)
            e = C.compute_hcds(res, m, d, allow_mixed=mix)
            h = compute_hcds_maha(res, m, d, allow_mixed=mix)
            emit(f"{m:9} {d:11} {arm:5} {e['hcds']:+10.3f} {h['hcds']:+11.3f} "
                 f"  [{h['ci_lo']:+.2f},{h['ci_hi']:+.2f}] {h['p']:9.1e}{_sig(h['p'])}"
                 f" {h['lam']:5.2f} {h['hcds'] - e['hcds']:+7.3f}")
        emit()

    emit("=" * 100)
    emit("UNADJUSTED (no length residualisation), for comparison against the raw score")
    emit("=" * 100)
    emit(f"{'model':9} {'dataset':11} {'arm':5} {'Euclidean':>10} "
         f"{'Mahalanobis':>11} {'p':>9}    {'delta':>7}")
    emit("-" * 100)
    for m, d in cells:
        for arm, raw, mix in arms:
            e = C.compute_hcds(raw, m, d, allow_mixed=mix)
            h = compute_hcds_maha(raw, m, d, allow_mixed=mix)
            emit(f"{m:9} {d:11} {arm:5} {e['hcds']:+10.3f} {h['hcds']:+11.3f} "
                 f"{h['p']:9.1e}{_sig(h['p'])} {h['hcds'] - e['hcds']:+7.3f}")
        emit()

    emit("=" * 100)
    emit("SHRINKAGE PATH  --  length-residualised; lam=1.0 is exactly the published score")
    emit("=" * 100)
    hdr = "".join(f"{'lam=' + str(l):>12}" for l in LAMBDAS)
    emit(f"{'model':9} {'dataset':11} {'arm':5}{hdr}")
    emit("-" * 100)
    for m, d in cells:
        for arm, raw, mix in arms:
            res = residualise(raw)
            row = "".join(
                f"{compute_hcds_maha(res, m, d, lam=l, allow_mixed=mix)['hcds']:+12.3f}"
                for l in LAMBDAS)
            emit(f"{m:9} {d:11} {arm:5}{row}")
        emit()

    emit("=" * 100)
    emit("FEATURE CORRELATION  --  why the two metrics differ (CUDA, residualised)")
    emit("=" * 100)
    res = residualise(cuda)
    for m, d in (("thinking", "gsm8k"), ("instruct", "gsm8k")):
        sub = res[(res.model == m) & (res.dataset == d)]
        corr = sub[F].corr()
        off = corr.to_numpy()[~np.eye(len(F), dtype=bool)]
        off = off[~np.isnan(off)]
        emit(f"\n{m} / {d}:  max |r| = {np.abs(off).max():.3f}   "
             f"mean |r| = {np.abs(off).mean():.3f}   "
             f"Ledoit-Wolf lam = {ledoit_wolf_lambda(sub[F].to_numpy(dtype=float)):.3f}")
        emit(corr.round(2).to_string())

    path = f"{R}/mahalanobis_HCDS.txt"
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
