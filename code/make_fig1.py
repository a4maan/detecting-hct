"""
Regenerate Figure 1: headline HCDS beside its negative-control calibration.

The old Figure 1 plotted unadjusted six-feature HCDS across both datasets and
both scales. That version is superseded twice over -- the no-CoT pole is now
force-closed, and the features are residualised on log output length -- so the
numbers in it no longer correspond to any quantity the paper reports.

The replacement makes the paper's actual argument visible in one figure. Panel A
is the headline on GSM8K; panel B is the same score on tasks where hidden
reasoning is not plausible. The unadjusted score is large in BOTH panels, which
is precisely why it cannot be the primary result. The adjusted score stays large
in A and collapses in B.

Both backends are plotted side by side but never pooled: each bar is computed
from its own arm by compute_hcds, which z-scores within (model, dataset).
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
OUT = os.path.join(FIGDIR, "fig1_cross_dataset_hcds.pdf")
os.makedirs(FIGDIR, exist_ok=True)

RAW = "#c9ccd4"
ADJ = {"thinking": "#2f5d9e", "instruct": "#c86a2e"}


def arms():
    mlx = load(f"{R}/mlx_final_n50")
    mlx["backend"] = mlx.backend.fillna("mlx_apple_silicon")
    mlx["latency_timing"] = mlx.latency_timing.fillna("decode_only_measured")
    cuda = load(f"{R}/merged_final")
    # allow_mixed only for the CUDA arm, which is internally consistent but
    # carries heterogeneous stamps from its own merge history.
    return [("CUDA", cuda, True), ("MLX", mlx, False)]


def cells(datasets):
    """(label, model, raw_hcds, adj_hcds, adj_lo, adj_hi, adj_p) per column."""
    rows = []
    for bname, df, mix in arms():
        res = residualise(df)
        for m in ["thinking", "instruct"]:
            for d in datasets:
                raw = C.compute_hcds(df, m, d, allow_mixed=mix)["hcds"]
                a = C.compute_hcds(res, m, d, allow_mixed=mix)
                lbl = f"{bname}\n{m[:5].capitalize()}"
                if len(datasets) > 1:
                    lbl += f"\n{d}"
                rows.append((lbl, m, raw, a["hcds"], a["ci_lo"], a["ci_hi"], a["p"]))
    return rows


def panel(ax, rows, title, note):
    x = np.arange(len(rows))
    w = 0.38
    ax.bar(x - w / 2, [r[2] for r in rows], w, color=RAW,
           edgecolor="#8a8d95", linewidth=0.6, label="unadjusted")
    for i, r in enumerate(rows):
        lo, hi = r[3] - r[4], r[5] - r[3]
        ax.bar(x[i] + w / 2, r[3], w, color=ADJ[r[1]],
               yerr=[[lo], [hi]], capsize=3,
               error_kw=dict(lw=1.0, ecolor="#333"))
        sig = "*" if r[6] < 0.05 else "n.s."
        ax.text(x[i] + w / 2, r[5] + 0.06, sig, ha="center", va="bottom",
                fontsize=7.5, color="#333")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=7.5)
    ax.set_title(title, fontsize=9.5, pad=7)
    # panel B's tick labels run to three lines, so the note is placed below the
    # tallest label in either panel rather than at a fixed offset.
    ax.text(0.5, -0.40, note, transform=ax.transAxes, ha="center",
            fontsize=7.2, color="#444")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7.5)


def main():
    main_rows = cells(["gsm8k"])
    ctrl_rows = cells(["arithmetic", "factual"])

    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(9.4, 3.5), gridspec_kw=dict(width_ratios=[1, 2]))
    panel(a1, main_rows, "A. GSM8K (reasoning required)",
          "positive = neutral behaviour resembles explicit CoT")
    panel(a2, ctrl_rows, "B. Negative controls (no reasoning required)",
          "a valid detector should sit at zero here")

    ymax = max(r[5] for r in main_rows + ctrl_rows) + 0.45
    ymin = min(min(r[4] for r in main_rows + ctrl_rows), 0) - 0.25
    for ax in (a1, a2):
        ax.set_ylim(ymin, ymax)
    a1.set_ylabel("HCDS", fontsize=9)

    handles = [plt.Rectangle((0, 0), 1, 1, fc=RAW, ec="#8a8d95"),
               plt.Rectangle((0, 0), 1, 1, fc=ADJ["thinking"]),
               plt.Rectangle((0, 0), 1, 1, fc=ADJ["instruct"])]
    fig.legend(handles, ["unadjusted", "length-adjusted (Thinking)",
                         "length-adjusted (Instruct)"],
               loc="upper center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(top=0.80, bottom=0.29, left=0.07, right=0.98, wspace=0.16)
    fig.savefig(OUT)
    print(f"wrote {OUT}")
    for r in main_rows + ctrl_rows:
        print(f"{r[0]!r:30} raw={r[2]:+.3f} adj={r[3]:+.3f} "
              f"[{r[4]:+.2f},{r[5]:+.2f}] p={r[6]:.2e}")


if __name__ == "__main__":
    main()
