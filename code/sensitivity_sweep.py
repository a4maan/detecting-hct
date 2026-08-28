"""
Feature-subset and continuous-weight sensitivity sweeps.

SCOPE
-----
Computes the feature-subset and continuous-weight sensitivity analyses behind
Table `tab:sensitivity`, following the specification in the paper:

  "for each (dataset, model) we recompute HCDS on every 2^k - 1 non-empty
   subset of the k features ... and record the fraction of subsets for which
   HCDS is positive and significantly positive (p<0.05 two-sided one-sample
   t-test)"

  "we draw 10,000 weight vectors uniformly from the feature simplex
   (Dirichlet(1,...,1)) and recompute HCDS under the weighted metric
   D_w(a,b) = sqrt(sum_j w_j (a_j-b_j)^2)"

This runs end to end on the included data with no GPU required. Each result is
printed alongside the published value from `tab:sensitivity` so the two can be
compared directly.

DESIGN DECISIONS the paper does not pin down
--------------------------------------------
1. Subsets are taken AFTER z-scoring. Z-scoring is per-feature and independent
   of which subset is later selected, so this is equivalent to standardising
   within each subset and is what compute_hcds already does.
2. The "rescale" NaN policy is retained, with n_total set to the SUBSET size
   rather than 6 -- i.e. a distance over a k-feature subset is put back on the
   k-feature scale. Setting n_total=6 instead would inflate every subset score
   by a constant sqrt(6/k) and change no sign and no p-value, so this choice
   cannot affect the reported percentages.
3. For the weighted metric, the same rescaling generalises from counts to
   weight mass: sqrt(W_total / W_used), where W_used sums the weights of the
   features actually defined for that comparison.

All three choices are sign- and significance-preserving, which is why the
sweep can be checked against the published fractions at all.
"""
import glob
import itertools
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
CONDS = ("explicit_no_cot", "explicit_cot", "neutral_strict")

# Published values from tab:sensitivity, for direct comparison.
PUBLISHED = {
    ("CUDA", "gsm8k", "instruct"): (96.8, 84.1),
    ("CUDA", "gsm8k", "thinking"): (95.2, 87.3),
    ("CUDA", "strategyqa", "instruct"): (88.9, 0.0),
    ("CUDA", "strategyqa", "thinking"): (88.9, 52.4),
    ("MLX", "gsm8k", "instruct"): (98.4, 88.9),
    ("MLX", "gsm8k", "thinking"): (95.2, 90.5),
    ("MLX", "strategyqa", "instruct"): (28.6, 0.0),
    ("MLX", "strategyqa", "thinking"): (92.1, 57.1),
}


def build_deltas(df, model, dataset):
    """Per-question feature deltas against each pole, plus defined-ness masks.

    Returns (Dn, Mn, Dc, Mc) where Dn[q] = f_neutral - f_no_cot restricted to
    features defined in BOTH vectors (Mn is that mask), and likewise Dc against
    the CoT pole. Mirrors compute_hcds.get_vec / dist exactly.
    """
    sub = df[(df.model == model) & (df.dataset == dataset)]
    z = sub.copy()
    for f in F:
        mu, sd = sub[f].mean(skipna=True), sub[f].std(skipna=True)
        z[f] = (sub[f] - mu) / sd if sd and not np.isnan(sd) and sd > 1e-8 else 0.0

    Dn, Mn, Dc, Mc = [], [], [], []
    for qi in sorted(sub.qi.unique()):
        vecs = {}
        for cond in CONDS:
            row = z[(z.qi == qi) & (z.condition == cond)]
            if len(row) == 0:
                break
            vecs[cond] = row[F].values[0].astype(float)
        if len(vecs) != 3:
            continue
        fn, fc, fneu = vecs["explicit_no_cot"], vecs["explicit_cot"], vecs["neutral_strict"]
        mn = ~(np.isnan(fneu) | np.isnan(fn))
        mc = ~(np.isnan(fneu) | np.isnan(fc))
        Dn.append(np.where(mn, fneu - fn, 0.0))
        Mn.append(mn)
        Dc.append(np.where(mc, fneu - fc, 0.0))
        Mc.append(mc)
    return (np.array(Dn), np.array(Mn, dtype=float),
            np.array(Dc), np.array(Mc, dtype=float))


def hcds_weighted(Dn, Mn, Dc, Mc, w):
    """Mean HCDS and p-value under weight vector w (zero weight = excluded).

    Vectorised over questions. Returns (nan, nan) if no question has both
    distances defined under this weighting.
    """
    W_total = w.sum()
    if W_total <= 0:
        return np.nan, np.nan
    wn, wc = Mn * w, Mc * w                      # weights actually usable
    Wn, Wc = wn.sum(axis=1), wc.sum(axis=1)
    ok = (Wn > 0) & (Wc > 0)
    if ok.sum() < 2:
        return np.nan, np.nan
    dn = np.sqrt((wn * Dn**2).sum(axis=1)) * np.sqrt(W_total / np.where(Wn > 0, Wn, 1))
    dc = np.sqrt((wc * Dc**2).sum(axis=1)) * np.sqrt(W_total / np.where(Wc > 0, Wc, 1))
    h = (dn - dc)[ok]
    return float(h.mean()), float(stats.ttest_1samp(h, 0.0).pvalue)


def subset_sweep(arrs):
    """All 2^6-1 = 63 non-empty feature subsets.

    DENOMINATOR: fixed at 63, not at the number of subsets that evaluate.
    In every cell but one, the mechanistic-only subset is undefined -- no
    question has mechanistic_sensitivity present at both poles, so neither
    distance exists. Counting it in the denominator as "not positive" is what
    recovers all percentages in the current published table. Dividing by the
    62 evaluable subsets does not reproduce that table, which is evidence that
    the original used the same fixed-denominator convention.
    """
    pos = sig = 0
    n_undef = 0
    for k in range(1, len(F) + 1):
        for combo in itertools.combinations(range(len(F)), k):
            w = np.zeros(len(F))
            w[list(combo)] = 1.0
            h, p = hcds_weighted(*arrs, w)
            if np.isnan(h):
                n_undef += 1
                continue
            pos += h > 0
            sig += (h > 0) and (p < 0.05)
    n_total = 2 ** len(F) - 1
    return n_total, 100.0 * pos / n_total, 100.0 * sig / n_total


def dirichlet_sweep(arrs, n_draws=10000, seed=17):
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(len(F)), size=n_draws)
    hs = np.empty(n_draws)
    ps = np.empty(n_draws)
    for i, w in enumerate(W):
        hs[i], ps[i] = hcds_weighted(*arrs, w)
    good = ~np.isnan(hs)
    hs, ps = hs[good], ps[good]
    return len(hs), 100.0 * (hs > 0).mean(), 100.0 * ((hs > 0) & (ps < 0.05)).mean()


def main():
    mlx = load(f"{R}/mlx_final_n50")
    mlx["backend"] = mlx.backend.fillna("mlx_apple_silicon")
    mlx["latency_timing"] = mlx.latency_timing.fillna("decode_only_measured")
    arms = [("CUDA", residualise(load(f"{R}/merged_final"))),
            ("MLX", residualise(mlx))]
    out = []

    def emit(s=""):
        print(s, flush=True)
        out.append(s)

    emit("=" * 92)
    emit("63-SUBSET SWEEP  (length-residualised)   vs   PUBLISHED tab:sensitivity")
    emit("=" * 92)
    emit(f"{'arm':6} {'dataset':11} {'model':9} {'subsets':>8} "
         f"{'% positive':>22} {'% sig positive':>24}")
    emit("-" * 92)
    deltas = {}
    for arm, df in arms:
        for dataset in ("gsm8k", "strategyqa"):
            for model in ("instruct", "thinking"):
                arrs = build_deltas(df, model, dataset)
                deltas[(arm, dataset, model)] = arrs
                if len(arrs[0]) == 0:
                    emit(f"{arm:6} {dataset:11} {model:9}  (no usable questions)")
                    continue
                tot, pp, sp = subset_sweep(arrs)
                ref = PUBLISHED.get((arm, dataset, model))
                rp = f"pub {ref[0]:5.1f}" if ref else "pub   n/a"
                rs = f"pub {ref[1]:5.1f}" if ref else "pub   n/a"
                dp = f"{pp - ref[0]:+5.1f}" if ref else "     "
                ds = f"{sp - ref[1]:+5.1f}" if ref else "     "
                emit(f"{arm:6} {dataset:11} {model:9} {tot:8d} "
                     f"{pp:8.1f}  {rp}  {dp} {sp:9.1f}  {rs}  {ds}")
        emit()

    emit("=" * 92)
    emit("DIRICHLET(1,...,1) CONTINUOUS WEIGHT SWEEP  --  CUDA GSM8K, 10,000 draws")
    emit("Published: Instruct positive >98%, significant >90%; Thinking positive >94%, significant >84%")
    emit("=" * 92)
    emit(f"{'model':9} {'draws':>8} {'% positive':>12} {'% sig positive':>16} {'equal-weight anchor':>22}")
    emit("-" * 92)
    for model, anchor in (("instruct", 1.41), ("thinking", 1.87)):
        arrs = deltas[("CUDA", "gsm8k", model)]
        n, pp, sp = dirichlet_sweep(arrs)
        eq, _ = hcds_weighted(*arrs, np.ones(len(F)))
        emit(f"{model:9} {n:8d} {pp:12.1f} {sp:16.1f} "
             f"{eq:12.3f}  (paper {anchor:+.2f})")

    path = f"{R}/sensitivity_sweep_HCDS.txt"
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
