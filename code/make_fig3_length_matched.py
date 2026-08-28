"""
Figure 3: length-matched HCDS by output-length tier.

SCOPE
-----
Splits GSM8K questions into tertiles by explicit-CoT output length, following
the paper's description of `tab:length-matched` ("tertile boundaries are
tertiles of explicit-CoT output length per model"), and plots HCDS within each
tier for both models, unadjusted and length-residualised. Runs on the included
data; no GPU required.

"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from hcds_utils import (MODEL_COLOR, cot_lengths, load_cuda, per_question_hcds,
                        savefig)
from length_residualised_hcds import residualise

TIERS = ("short", "medium", "long")


def tiers_for(df, model, dataset="gsm8k"):
    """Tertile-split questions by explicit-CoT length; HCDS within each tier."""
    hq = per_question_hcds(df, model, dataset)
    lens = cot_lengths(df, model, dataset)
    qs = [q for q in hq if q in lens and not np.isnan(lens[q])]
    L = np.array([lens[q] for q in qs], dtype=float)
    V = np.array([hq[q] for q in qs], dtype=float)
    t1, t2 = np.percentile(L, [100 / 3, 200 / 3])
    masks = {"short": L <= t1, "medium": (L > t1) & (L <= t2), "long": L > t2}
    out = {}
    for name, m in masks.items():
        if m.sum() < 2:
            continue
        out[name] = dict(n=int(m.sum()), cot_tok=float(L[m].mean()),
                         hcds=float(V[m].mean()),
                         p=float(stats.ttest_1samp(V[m], 0.0).pvalue))
    return out


def main():
    cuda = load_cuda()
    variants = [("unadjusted", cuda), ("length-residualised", residualise(cuda))]

    print("Length-matched tiers, CUDA GSM8K")
    results = {}
    for label, df in variants:
        print(f"\n  --- {label} ---")
        for model in ("instruct", "thinking"):
            res = tiers_for(df, model)
            results[(label, model)] = res
            for t in TIERS:
                if t not in res:
                    continue
                r = res[t]
                print(f"    {model:9} {t:7} n={r['n']:2d} "
                      f"CoTtok={r['cot_tok']:7.1f} HCDS={r['hcds']:+.3f} "
                      f"p={r['p']:.1e}")

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
    for ax, (label, _) in zip(axes, variants):
        x = np.arange(len(TIERS))
        w = 0.38
        for i, model in enumerate(("instruct", "thinking")):
            res = results[(label, model)]
            vals = [res.get(t, {}).get("hcds", np.nan) for t in TIERS]
            ax.bar(x + (i - 0.5) * w, vals, w, color=MODEL_COLOR[model],
                   label=model.capitalize())
            for xi, t in zip(x, TIERS):
                r = res.get(t)
                if r and r["p"] >= 0.05:
                    ax.text(xi + (i - 0.5) * w, r["hcds"] + 0.05, "n.s.",
                            ha="center", va="bottom", fontsize=6.5, color="#444")
        ax.axhline(0, color="#333", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([t.capitalize() for t in TIERS], fontsize=8)
        ax.set_title(label, fontsize=9.5)
        ax.set_xlabel("explicit-CoT output-length tertile", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("HCDS", fontsize=9)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Length-matched HCDS by output-length tier "
                 "(GSM8K n=50, CUDA)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    savefig(fig, "fig3_length_matched_n50.pdf")


if __name__ == "__main__":
    main()
