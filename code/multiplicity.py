"""
Multiple-comparisons correction across the families of tests the paper reports.

SCOPE
-----
Every HCDS value in the paper carries an uncorrected two-sided one-sample
t-test. This script enumerates the families those tests fall into, applies
Holm-Bonferroni (family-wise error rate) and Benjamini-Hochberg (false
discovery rate) within each, and reports whether any reported conclusion
changes at alpha = 0.05.

The families are defined by what each test is used to claim, not by what is
convenient to pool:

  primary        The 16 length-adjusted HCDS cells: 2 backends x 2 models x
                 4 datasets (gsm8k, strategyqa, arithmetic, factual). These
                 carry the paper's confirmatory claims, including the
                 negative-control calibration, and are corrected together.
  unadjusted     The same 16 cells before length residualisation. Reported
                 separately because they are diagnostic -- they motivate the
                 adjustment rather than support a claim about hidden CoT.
  ablation       The 24 leave-one-out configurations (6 features dropped in
                 turn x 2 models x 2 backends) on length-adjusted GSM8K.
                 Robustness probes around an already-tested claim.
  sweep          The 63 non-empty feature subsets per (backend, model) on
                 length-adjusted GSM8K, behind tab:sensitivity. The paper
                 reports the FRACTION significantly positive, so correction is
                 applied within each sweep and the fraction recomputed.

Correcting the negative controls alongside the positive cells is deliberate and
conservative in the direction that matters: a control that is non-significant
uncorrected stays non-significant corrected, so pooling cannot manufacture the
calibration result, only make the positive cells harder to declare.

No GPU. Runs in about a minute on a laptop.

Usage:
    python multiplicity.py            # all families
    python multiplicity.py primary    # one family
"""
import contextlib
import io
import itertools
import sys

import numpy as np

import compute_hcds as C
from hcds_utils import FEATURES, load_cuda, load_mlx
from length_residualised_hcds import residualise

ALPHA = 0.05
DATASETS = ("gsm8k", "strategyqa", "arithmetic", "factual")
MODELS = ("thinking", "instruct")


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values (monotone, in input order)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


def bh(pvals):
    """Benjamini-Hochberg step-up adjusted p-values (monotone, in input order)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    running = 1.0
    for i, idx in enumerate(order):
        rank = m - i
        running = min(running, m * p[idx] / rank)
        adj[idx] = min(running, 1.0)
    return adj


def arms():
    return (("CUDA", load_cuda(), True), ("MLX", load_mlx(), False))


def report(title, rows, note=""):
    """rows: (label, hcds, p) -- prints raw/Holm/BH side by side."""
    ps = [r[2] for r in rows]
    h, b = holm(ps), bh(ps)
    print("\n" + "=" * 86)
    print(f"{title}   (m = {len(rows)} tests, alpha = {ALPHA})")
    if note:
        print(note)
    print("=" * 86)
    print(f"{'cell':<34} {'HCDS':>8} {'p (raw)':>11} {'p (Holm)':>11} "
          f"{'p (BH)':>11} {'sig':>7}")
    flips = []
    for (label, val, p), ph, pb in zip(rows, h, b):
        raw_sig, holm_sig = p < ALPHA, ph < ALPHA
        mark = "yes" if holm_sig else "no"
        if raw_sig != holm_sig:
            mark += " <-FLIP"
            flips.append((label, p, ph))
        print(f"{label:<34} {val:>+8.3f} {p:>11.3g} {ph:>11.3g} {pb:>11.3g} {mark:>7}")
    n_raw = sum(1 for _, _, p in rows if p < ALPHA)
    n_holm = int((h < ALPHA).sum())
    n_bh = int((b < ALPHA).sum())
    print("-" * 86)
    print(f"significant at {ALPHA}:  raw {n_raw}/{len(rows)}   "
          f"Holm {n_holm}/{len(rows)}   BH {n_bh}/{len(rows)}")
    if flips:
        for label, p, ph in flips:
            print(f"  FLIPPED: {label}  p={p:.4g} -> Holm {ph:.4g}")
    else:
        print("  no cell changes significance status under either correction")
    return flips


def primary(adjust=True):
    rows = []
    for arm, df, mix in arms():
        use = residualise(df) if adjust else df
        for model in MODELS:
            for ds in DATASETS:
                r = quiet(C.compute_hcds, use, model, ds, allow_mixed=mix)
                rows.append((f"{arm} {model} {ds}", r["hcds"], r["p"]))
    kind = "length-adjusted" if adjust else "unadjusted"
    return report(f"PRIMARY FAMILY -- {kind} HCDS, all (backend, model, dataset) cells",
                  rows,
                  "Includes the four negative-control cells per backend; see module docstring.")


def _hcds_on(df, model, feats, mix):
    """HCDS over a feature subset, matching make_fig2/sensitivity_sweep exactly:
    FEATURES is narrowed so n_total is the subset size, not 6."""
    keep = list(C.FEATURES)
    C.FEATURES = list(feats)
    try:
        return quiet(C.compute_hcds, df, model, "gsm8k", allow_mixed=mix)
    finally:
        C.FEATURES = keep


def ablation():
    rows = []
    for arm, df, mix in arms():
        adj = residualise(df)
        for model in MODELS:
            for drop in FEATURES:
                keep = [f for f in FEATURES if f != drop]
                r = _hcds_on(adj, model, keep, mix)
                rows.append((f"{arm} {model} -{drop}", r["hcds"], r["p"]))
    return report("ABLATION FAMILY -- leave-one-out on length-adjusted GSM8K", rows)


def sweep():
    print("\n" + "=" * 86)
    print("SWEEP FAMILY -- 63 feature subsets per (backend, model), "
          "length-adjusted GSM8K")
    print("=" * 86)
    print(f"{'cell':<22} {'frac sig (raw)':>16} {'frac sig (Holm)':>17} "
          f"{'frac sig (BH)':>15}")
    out = []
    for arm, df, mix in arms():
        adj = residualise(df)
        for model in MODELS:
            ps = []
            for k in range(1, len(FEATURES) + 1):
                for sub in itertools.combinations(FEATURES, k):
                    r = _hcds_on(adj, model, sub, mix)
                    # the paper counts subsets that are POSITIVE and significant
                    ps.append(r["p"] if r["hcds"] > 0 else 1.0)
            ps = np.array(ps)
            fr = (ps < ALPHA).mean()
            fh = (holm(ps) < ALPHA).mean()
            fb = (bh(ps) < ALPHA).mean()
            print(f"{arm + ' ' + model:<22} {fr:>15.1%} {fh:>16.1%} {fb:>14.1%}")
            out.append((f"{arm} {model}", fr, fh, fb))
    return out


SECTIONS = {"primary": lambda: primary(True),
            "unadjusted": lambda: primary(False),
            "ablation": ablation,
            "sweep": sweep}

if __name__ == "__main__":
    want = sys.argv[1:] or list(SECTIONS)
    bad = [w for w in want if w not in SECTIONS]
    if bad:
        sys.exit(f"unknown section(s): {bad}; choose from {list(SECTIONS)}")
    for w in want:
        SECTIONS[w]()
    print()
