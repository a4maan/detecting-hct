"""Generate the methodology pipeline graphic used by the workshop papers."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from hcds_utils import FIGDIR


OUT = os.environ.get(
    "HCDS_PIPELINE_OUT",
    os.path.join(FIGDIR, "figure_c1_pipeline.png"),
)

TEAL = "#2a6f7f"
GREEN = "#357f62"
BLUE = "#2f5f88"
INK = "#1c2529"
MUTED = "#5b666e"
PALE = "#eef2f4"
BORDER = "#c8ced4"


def box(ax, x, y, w, h, title, lines, color):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.006",
            facecolor="white",
            edgecolor=BORDER,
            linewidth=1.0,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x, y + h - 0.047),
            w,
            0.047,
            boxstyle="round,pad=0.004,rounding_size=0.006",
            facecolor=color,
            edgecolor=color,
        )
    )
    ax.add_patch(plt.Rectangle((x, y + h - 0.049), w, 0.024, color=color, ec="none"))
    ax.text(x + 0.012, y + h - 0.024, title, color="white", fontsize=11,
            weight="bold", va="center")
    top = y + h - 0.064
    step = (h - 0.074) / max(len(lines), 1)
    for i, line in enumerate(lines):
        ax.text(x + 0.012, top - i * step, line, color=INK if i == 0 else MUTED,
                fontsize=8.1, va="top")


def band(ax, y, text, bold=False):
    ax.add_patch(
        FancyBboxPatch(
            (0.03, y),
            0.94,
            0.043,
            boxstyle="round,pad=0.003,rounding_size=0.006",
            facecolor=PALE,
            edgecolor="none",
        )
    )
    ax.text(0.5, y + 0.0215, text, ha="center", va="center", fontsize=8.6,
            color=INK, weight="bold" if bold else "normal")


def main():
    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.03, 0.975, "S E T U P", color=MUTED, fontsize=11, weight="bold", va="top")
    box(ax, 0.03, 0.735, 0.285, 0.19, "Task families", [
        "Primary grid: four families, n=50 each",
        "GSM8K · StrategyQA",
        "Arithmetic · factual lookup (controls)",
        "Separate GSM8K n=500 length diagnostic",
    ], TEAL)
    box(ax, 0.3575, 0.735, 0.285, 0.19, "Models & backends", [
        "Qwen3-4B-Instruct-2507",
        "Qwen3-4B-Thinking-2507",
        "CUDA bf16 · MLX 8-bit",
        "Greedy decoding · seed 17",
    ], TEAL)
    box(ax, 0.685, 0.735, 0.285, 0.19, "Prompts and caps", [
        "explicit_cot · explicit_no_cot · neutral_strict",
        "Thinking: force-close no-CoT and neutral",
        "Primary n=50 caps vary: 1024–6144",
        "n=500 diagnostic: CUDA, natural, cap 1024",
    ], TEAL)
    band(ax, 0.675, "Primary grid: 2 models × 3 prompts × 50 questions × 4 families = 1200 cells per backend; n=500 diagnostic is separate")

    ax.text(0.03, 0.635, "P I P E L I N E", color=MUTED, fontsize=11, weight="bold", va="top")
    widths = [0.215, 0.215, 0.215, 0.215]
    xs = [0.03, 0.272, 0.514, 0.756]
    titles = ["Baseline generation", "Paraphrase (×2)", "Perturbation (×1)", "Mechanistic (n=50)"]
    lines = [
        ["Greedy generation + entropy capture", "latency · entropy mean and slope"],
        ["Two sampled rewordings", "paraphrase consistency"],
        ["One fixed distractor-clause re-run", "perturbation Δ accuracy"],
        ["Gradient×activation anchors", "residual zero-out at layer 18"],
    ]
    for x, w, title, body in zip(xs, widths, titles, lines):
        box(ax, x, 0.45, w, 0.14, title, body, GREEN)

    band(ax, 0.375, "Unadjusted diagnostic: z-score raw features within each (backend, model, dataset) group")
    band(ax, 0.315, "Primary: residualise each raw feature on log n_gen, then z-score the residuals within the same group", bold=True)

    ax.text(0.03, 0.27, "R E S U L T", color=MUTED, fontsize=11, weight="bold", va="top")
    box(ax, 0.03, 0.04, 0.285, 0.18, "HCDS (per question)", [
        "D(neutral, no-CoT) − D(neutral, CoT)",
        "Euclidean · pair-specific features",
        "dimension-rescaled primary policy",
    ], BLUE)
    box(ax, 0.3575, 0.04, 0.285, 0.18, "Statistical aggregation", [
        "Mean over questions",
        "Bootstrap CI: 1000 · seed 17",
        "Two-sided one-sample t-test",
        "Reported per backend/model/dataset",
    ], BLUE)
    box(ax, 0.685, 0.04, 0.285, 0.18, "Interpretation", [
        "> 0: neutral aligns more with CoT",
        "≈ 0: comparable alignment",
        "< 0: neutral aligns more with no-CoT",
        "Alignment evidence, not trace recovery",
    ], BLUE)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight", pad_inches=0.08)
    stem, _ = os.path.splitext(OUT)
    fig.savefig(stem + ".svg", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"wrote {OUT} and {stem + '.svg'}")


if __name__ == "__main__":
    main()
