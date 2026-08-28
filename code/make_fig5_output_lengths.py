"""
Figure 5: output-length distributions by prompt condition.

SCOPE
-----
Plots the distribution of generated tokens for each prompt condition on GSM8K,
for both models, with the 1024-token generation cap marked. Runs on the
included data; no GPU required.

This plots the n=50 force-closed sample, and writes to
`fig5_output_lengths_n50.pdf`.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from hcds_utils import COND_COLOR, CONDS, load_cuda, savefig

CAP = 1024
ORDER = ("explicit_cot", "neutral_strict", "explicit_no_cot")


def main():
    cuda = load_cuda()
    g = cuda[cuda.dataset == "gsm8k"]
    n_q = int(g.qi.nunique())
    print(f"GSM8K questions available: n={n_q}")

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    for ax, model in zip(axes, ("instruct", "thinking")):
        sub = g[g.model == model]
        data, labels, colors = [], [], []
        print(f"\n  {model}:")
        for cond in ORDER:
            v = sub[sub.condition == cond].n_gen_tokens.dropna().to_numpy(dtype=float)
            if not len(v):
                continue
            data.append(v)
            labels.append(cond.replace("_", "\n"))
            colors.append(COND_COLOR[cond])
            print(f"    {cond:16} n={len(v):3d} mean={v.mean():7.1f} "
                  f"median={np.median(v):7.1f} p95={np.percentile(v, 95):7.1f}")

        parts = ax.violinplot(data, showmedians=True, widths=0.8)
        for body, c in zip(parts["bodies"], colors):
            body.set_facecolor(c)
            body.set_alpha(0.75)
        for key in ("cbars", "cmins", "cmaxes", "cmedians"):
            if key in parts:
                parts[key].set_color("#333")
                parts[key].set_linewidth(0.9)
        ax.axhline(CAP, ls="--", lw=0.9, color="#a33",
                   label=f"{CAP}-token generation cap")
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_yscale("log")
        ax.set_title(f"Qwen3-4B-{model.capitalize()}", fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("generated tokens (log scale)", fontsize=9)
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle(f"Output-length distributions by prompt condition — "
                 f"GSM8K n={n_q}", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    savefig(fig, "fig5_output_lengths_n50.pdf")


if __name__ == "__main__":
    main()
