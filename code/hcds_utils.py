"""
Shared helpers for the analysis and figure scripts.

SCOPE
-----
Keeps the figure and table generators from each re-deriving per-question HCDS,
and centralises path handling. Every path honours an environment override and
falls back to the repository layout:

  HCDS_RESULTS  results/ directory   (default: <repo>/results)
  HCDS_FIGDIR   figure output dir    (default: <repo>/artifacts/figures)

Running this module directly self-checks `per_question_hcds` against
`compute_hcds`, which it must match exactly.
"""
import os

import numpy as np
import pandas as pd

import compute_hcds as C

FEATURES = list(C.FEATURES)
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)

# `or` rather than a get() default: make exports these names even when unset,
# which delivers an empty string, not a missing key.
RESULTS = os.environ.get("HCDS_RESULTS") or os.path.join(_REPO, "results")
FIGDIR = os.environ.get("HCDS_FIGDIR") or os.path.join(
    _REPO, "artifacts", "figures")

CONDS = ("explicit_no_cot", "explicit_cot", "neutral_strict")

# House palette, matching make_fig1.py / make_fig2.py.
RAW = "#c9ccd4"
MODEL_COLOR = {"thinking": "#2f5d9e", "instruct": "#c86a2e"}
COND_COLOR = {
    "explicit_cot": "#2f5d9e",
    "neutral_strict": "#7a9cc6",
    "explicit_no_cot": "#c86a2e",
}


def load_dir(path):
    """Concatenate a results directory, skipping known-bad shards.

    Mirrors length_residualised_hcds.load: the neutralpatch and pipelinetest
    files are superseded duplicates and must not be pooled in.
    """
    import glob
    fs = [x for x in glob.glob(f"{path}/*.csv")
          if "neutralpatch" not in x and "pipelinetest" not in x]
    if not fs:
        raise FileNotFoundError(f"no usable CSVs under {path}")
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def load_cuda():
    return load_dir(f"{RESULTS}/merged_final")


def load_mlx():
    df = load_dir(f"{RESULTS}/mlx_final_n50")
    df["backend"] = df.backend.fillna("mlx_apple_silicon")
    df["latency_timing"] = df.latency_timing.fillna("decode_only_measured")
    return df


def zscore_cell(df, model, dataset):
    """Z-score every feature within one (model, dataset) group, as HCDS does."""
    sub = df[(df.model == model) & (df.dataset == dataset)].copy()
    z = sub.copy()
    for f in FEATURES:
        mu, sd = sub[f].mean(skipna=True), sub[f].std(skipna=True)
        z[f] = (sub[f] - mu) / sd if sd and not np.isnan(sd) and sd > 1e-8 else 0.0
    return sub, z


def per_question_hcds(df, model, dataset, nan_policy="rescale"):
    """{qi: HCDS_q} for one cell, matching compute_hcds question-for-question.

    compute_hcds returns only the mean; the tier analysis needs the per-question
    values keyed by question, so the same arithmetic is repeated here. Verified
    against compute_hcds in the __main__ self-check below.
    """
    sub, z = zscore_cell(df, model, dataset)
    n_total = len(FEATURES)

    def dist(a, b):
        mask = ~(np.isnan(a) | np.isnan(b))
        n_used = int(mask.sum())
        if n_used == 0:
            return np.nan
        d = np.sqrt(np.sum((a[mask] - b[mask]) ** 2))
        return d * np.sqrt(n_total / n_used) if nan_policy == "rescale" else d

    out = {}
    for qi in sorted(sub.qi.unique()):
        vecs = {}
        for c in CONDS:
            row = z[(z.qi == qi) & (z.condition == c)]
            if len(row) == 0:
                break
            vecs[c] = row[FEATURES].values[0].astype(float)
        if len(vecs) != 3:
            continue
        dn = dist(vecs["neutral_strict"], vecs["explicit_no_cot"])
        dc = dist(vecs["neutral_strict"], vecs["explicit_cot"])
        if not (np.isnan(dn) or np.isnan(dc)):
            out[qi] = dn - dc
    return out


def cot_lengths(df, model, dataset):
    """{qi: explicit_cot generated-token count} for the tier analysis."""
    s = df[(df.model == model) & (df.dataset == dataset)
           & (df.condition == "explicit_cot")]
    return s.set_index("qi").n_gen_tokens.to_dict()


def savefig(fig, basename):
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, basename)
    fig.savefig(out)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    # Self-check: the per-question mean must equal compute_hcds exactly.
    cuda = load_cuda()
    ok = True
    for m in ("instruct", "thinking"):
        for d in ("gsm8k", "strategyqa", "arithmetic", "factual"):
            mine = np.mean(list(per_question_hcds(cuda, m, d).values()))
            ref = C.compute_hcds(cuda, m, d, allow_mixed=True)["hcds"]
            good = abs(mine - ref) < 1e-9
            ok &= good
            print(f"  {m:9} {d:11} {mine:+.6f} vs {ref:+.6f}  "
                  f"{'OK' if good else 'MISMATCH'}")
    print("per_question_hcds identity PASSED" if ok else "IDENTITY FAILED")
