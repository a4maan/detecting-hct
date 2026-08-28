"""
Length-residualised HCDS, computed separately for each backend.

WHY
---
explicit_no_cot is degenerate: n_gen_tokens is exactly 6 at p5, p50 AND p95
(5 on MLX), against 118-4962 for the other two conditions. The three poles of
the contrast are therefore not comparable measurements for any feature that is
a statistic over generated tokens -- one pole is a 6-token sample.

Regressing each feature on log(n_gen_tokens) within (model, dataset) and keeping
the residual asks the conservative question: how much of HCDS is NOT explained
by how much the model chose to say?

Two features turn out to be almost entirely length:
  latency       +1.96 -> +0.13   (CUDA instruct/StrategyQA contribution)
  entropy_mean  +1.60 -> -0.00
entropy_slope largely survives (+0.41 -> +0.31; thinking +1.32 -> +1.11).

The backend replication alone could not have caught entropy_mean: both arms
share the same generation-length structure, so a length artifact is identical
on each. Only latency was exposed by the backend comparison, because MLX's
prefill:decode ratio happens to break the length->latency coupling.

CAVEAT
------
Residualising on output length is conservative, not obviously correct: if
length is a mediator (neutral prompt -> hidden reasoning -> more tokens) then
some real signal is removed with the artifact. Report both. The case for taking
the residualised version seriously is that its negative controls calibrate and
the raw version's do not.
"""
import glob, os, sys
import numpy as np, pandas as pd
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
import compute_hcds as C

F = list(C.FEATURES)
R = os.environ.get("HCDS_RESULTS") or os.path.join(_REPO, "results")


def load(p):
    fs = [x for x in glob.glob(f"{p}/*.csv")
          if "neutralpatch" not in x and "pipelinetest" not in x]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def residualise(df):
    out = df.copy()
    for (m, d), g in df.groupby(["model", "dataset"]):
        x = np.log(g.n_gen_tokens.clip(lower=1).astype(float))
        for f in F:
            ok = g[f].notna()
            if ok.sum() < 10 or g.loc[ok, f].std() == 0:
                continue
            b, a = np.polyfit(x[ok], g.loc[ok, f].astype(float), 1)
            out.loc[g.index[ok], f] = g.loc[ok, f] - (a + b * x[ok])
    return out


def main():
    mlx = load(f"{R}/mlx_final_n50")
    mlx["backend"] = mlx.backend.fillna("mlx_apple_silicon")
    mlx["latency_timing"] = mlx.latency_timing.fillna("decode_only_measured")
    cuda = load(f"{R}/merged_final")
    print(f"{'model':9} {'dataset':11} {'CUDA raw':>9} {'CUDA residualised':>28} "
          f"{'MLX raw':>9} {'MLX residualised':>28}")
    for m in ["instruct", "thinking"]:
        for d in ["gsm8k", "strategyqa", "arithmetic", "factual"]:
            cells = []
            for raw, mix in ((cuda, True), (mlx, False)):
                res = residualise(raw)
                cells.append(f"{C.compute_hcds(raw, m, d, allow_mixed=mix)['hcds']:+9.3f}")
                r = C.compute_hcds(res, m, d, allow_mixed=mix)
                cells.append(f"{r['hcds']:+7.3f} [{r['ci_lo']:+.2f},{r['ci_hi']:+.2f}] p={r['p']:.1e}")
            print(f"{m:9} {d:11} {cells[0]} {cells[1]:>28} {cells[2]} {cells[3]:>28}")


if __name__ == "__main__":
    main()
