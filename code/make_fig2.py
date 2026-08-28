"""
Regenerate Figure 2: leave-one-out feature ablation on the length-adjusted score.

The old Figure 2 ablated the unadjusted six-feature HCDS, which is no longer the
paper's primary quantity. Recomputing on residualised features changes the
conclusion in the paper's favour: every one of the 24 leave-one-out variants
(6 features x 2 models x 2 backends) stays positive and significant, and so does
the harsher both-entropy ablation.

Dropping latency raises HCDS on all four cells. That is the expected signature of
a feature whose length-explained component has been removed and whose remainder
is noise -- it can only add distance in both directions of the contrast.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
import compute_hcds as C
from length_residualised_hcds import load, residualise

R = os.environ.get("HCDS_RESULTS") or os.path.join(_REPO, "results")
FIGDIR = os.environ.get("HCDS_FIGDIR") or os.path.join(_REPO, "artifacts", "figures")
OUT = os.path.join(FIGDIR, "fig2_robustness_ablation.pdf")
os.makedirs(FIGDIR, exist_ok=True)
ALL = list(C.FEATURES)

SHORT = {"latency": "latency", "entropy_mean": "entropy mean",
         "entropy_slope": "entropy slope", "paraphrase_consistency": "paraphrase",
         "perturbation_sensitivity": "perturbation",
         "mechanistic_sensitivity": "mechanistic"}
LABELS = ["full"] + [f"$-$ {SHORT[f]}" for f in ALL] + ["$-$ both\nentropy"]
COL = {"thinking": "#2f5d9e", "instruct": "#c86a2e"}


def hcds(df, m, feats, mix):
    C.FEATURES = list(feats)
    try:
        return C.compute_hcds(df, m, "gsm8k", allow_mixed=mix)
    finally:
        C.FEATURES = ALL


def series(res, m, mix):
    variants = [ALL] + [[x for x in ALL if x != f] for f in ALL] \
        + [[x for x in ALL if not x.startswith("entropy")]]
    return [hcds(res, m, v, mix) for v in variants]


def main():
    mlx = load(f"{R}/mlx_final_n50")
    mlx["backend"] = mlx.backend.fillna("mlx_apple_silicon")
    mlx["latency_timing"] = mlx.latency_timing.fillna("decode_only_measured")
    cuda = load(f"{R}/merged_final")

    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.2), sharex=True, sharey=True)
    x = np.arange(len(LABELS))
    w = 0.38
    worst = 0.0

    for ax, (bname, df, mix) in zip(axes, (("PyTorch/CUDA, bf16", cuda, True),
                                           ("MLX, 8-bit", mlx, False))):
        res = residualise(df)
        for k, m in enumerate(["thinking", "instruct"]):
            rs = series(res, m, mix)
            worst = max(worst, max(r["p"] for r in rs))
            ax.bar(x + (k - 0.5) * w, [r["hcds"] for r in rs], w,
                   color=COL[m], label=m.capitalize(),
                   yerr=[[r["hcds"] - r["ci_lo"] for r in rs],
                         [r["ci_hi"] - r["hcds"] for r in rs]],
                   capsize=2, error_kw=dict(lw=0.8, ecolor="#333"))
            for i, r in enumerate(rs):
                if not (r["hcds"] > 0 and r["p"] < 0.05):
                    ax.text(x[i] + (k - 0.5) * w, r["ci_hi"] + 0.05, "n.s.",
                            ha="center", fontsize=6.5, color="#a33")
        ax.axhline(0, color="#333", lw=0.8)
        ax.set_title(bname, fontsize=9, loc="left", pad=4)
        ax.set_ylabel("HCDS", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7.5)

    axes[0].legend(fontsize=8, frameon=False, ncol=2, loc="upper right")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(LABELS, fontsize=7.5)
    fig.subplots_adjust(top=0.94, bottom=0.13, left=0.075, right=0.985, hspace=0.18)
    fig.savefig(OUT)
    print(f"wrote {OUT}; largest p across all 28 bars = {worst:.1e}")


if __name__ == "__main__":
    main()
