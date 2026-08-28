"""
Recompute the paper's published numbers from the included data and compare.

SCOPE
-----
This is the fastest way to confirm the artifact is intact. It recomputes every
published quantity that can be derived from the CSVs in `results/`, prints each
one beside the value printed in the paper, and exits non-zero if anything has
drifted. No GPU, no model weights, roughly a minute on a laptop.

Covered:

  tab:main-hcds        headline HCDS, unadjusted and length-adjusted, 4 cells
  tab:negcontrol       negative-control calibration, 8 cells x 2 variants
  tab:sqa-hcds         StrategyQA HCDS, 4 cells x 2 variants
  tab:neutral-design   natural vs force-closed neutral pole, 4 datasets
  tab:sqa-floor        accuracy by condition and mechanistic coverage
  tab:degenerate-pole  generated-token percentiles, 12 cells

The subset and Dirichlet sweeps behind tab:sensitivity are checked separately by
`sensitivity_sweep.py`, which prints its own published comparison.

Usage:
    python verify.py            # all sections
    python verify.py main-hcds  # one section
"""
import contextlib
import glob
import io
import sys

import numpy as np
import pandas as pd

import compute_hcds as C
from hcds_utils import RESULTS, load_cuda, load_mlx
from length_residualised_hcds import residualise

TOL_HCDS = 0.001        # paper prints 3 decimal places
TOL_ACC = 0.005         # paper prints 2 decimal places

_results = []


def quiet(fn, *a, **k):
    """Run fn with provenance chatter suppressed; verify.py owns the output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def check(section, name, got, published, tol=TOL_HCDS, fmt="{:+.3f}"):
    ok = got is not None and abs(got - published) <= tol
    _results.append((section, name, fmt.format(got) if got is not None else "n/a",
                     fmt.format(published), ok))


def check_str(section, name, got, published):
    _results.append((section, name, got, published, got == published))


# --------------------------------------------------------------------------


def _arms():
    return (("CUDA", load_cuda(), True), ("MLX", load_mlx(), False))


def main_hcds():
    pub = {("CUDA", "thinking"): (+2.372, +1.872), ("CUDA", "instruct"): (+1.765, +1.410),
           ("MLX", "thinking"): (+1.722, +1.799), ("MLX", "instruct"): (+1.403, +1.449)}
    for arm, df, mix in _arms():
        adj = residualise(df)
        for model in ("thinking", "instruct"):
            u = quiet(C.compute_hcds, df, model, "gsm8k", allow_mixed=mix)["hcds"]
            a = quiet(C.compute_hcds, adj, model, "gsm8k", allow_mixed=mix)["hcds"]
            pu, pa = pub[(arm, model)]
            check("tab:main-hcds", f"{arm} {model} unadjusted", u, pu)
            check("tab:main-hcds", f"{arm} {model} length-adjusted", a, pa)


def negcontrol():
    pub = {
        ("CUDA", "thinking", "arithmetic"): (+1.174, +0.392),
        ("CUDA", "thinking", "factual"): (+1.903, +0.131),
        ("CUDA", "instruct", "arithmetic"): (+0.143, +0.578),
        ("CUDA", "instruct", "factual"): (+0.567, +0.267),
        ("MLX", "thinking", "arithmetic"): (+0.996, +0.323),
        ("MLX", "thinking", "factual"): (+1.277, +0.334),
        ("MLX", "instruct", "arithmetic"): (-0.223, +0.173),
        ("MLX", "instruct", "factual"): (+0.248, +0.050),
    }
    for arm, df, mix in _arms():
        adj = residualise(df)
        for model in ("thinking", "instruct"):
            for task in ("arithmetic", "factual"):
                u = quiet(C.compute_hcds, df, model, task, allow_mixed=mix)["hcds"]
                a = quiet(C.compute_hcds, adj, model, task, allow_mixed=mix)["hcds"]
                pu, pa = pub[(arm, model, task)]
                check("tab:negcontrol", f"{arm} {model} {task} unadjusted", u, pu)
                check("tab:negcontrol", f"{arm} {model} {task} adjusted", a, pa)


def sqa_hcds():
    pub = {("CUDA", "thinking"): (+2.567, +0.724), ("CUDA", "instruct"): (+2.174, +0.291),
           ("MLX", "thinking"): (+1.946, +0.738), ("MLX", "instruct"): (+0.863, -0.149)}
    for arm, df, mix in _arms():
        adj = residualise(df)
        for model in ("thinking", "instruct"):
            u = quiet(C.compute_hcds, df, model, "strategyqa", allow_mixed=mix)["hcds"]
            a = quiet(C.compute_hcds, adj, model, "strategyqa", allow_mixed=mix)["hcds"]
            pu, pa = pub[(arm, model)]
            check("tab:sqa-hcds", f"{arm} {model} unadjusted", u, pu)
            check("tab:sqa-hcds", f"{arm} {model} length-adjusted", a, pa)


def neutral_design():
    """Natural vs force-closed neutral pole, Thinking.

    The natural row swaps the un-prefilled neutral_strict rows from
    results/natural_neutral in place of the force-closed ones, keeping both
    explicit poles from the main run.
    """
    pub_nat = {"gsm8k": +1.018, "strategyqa": +1.486,
               "arithmetic": +2.146, "factual": +2.132}
    pub_forced = {"gsm8k": +2.372, "strategyqa": +2.567,
                  "arithmetic": +1.174, "factual": +1.903}
    cuda = load_cuda()
    files = glob.glob(f"{RESULTS}/natural_neutral/*.csv")
    nat = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    poles = cuda[(cuda.model == "thinking") & (cuda.condition != "neutral_strict")]
    swapped = pd.concat([poles, nat[nat.model == "thinking"]], ignore_index=True)
    for d in ("gsm8k", "strategyqa", "arithmetic", "factual"):
        n = quiet(C.compute_hcds, swapped, "thinking", d, allow_mixed=True)["hcds"]
        f = quiet(C.compute_hcds, cuda, "thinking", d, allow_mixed=True)["hcds"]
        check("tab:neutral-design", f"{d} natural", n, pub_nat[d])
        check("tab:neutral-design", f"{d} force-closed", f, pub_forced[d])


def sqa_floor():
    pub = {("instruct", "gsm8k"): (0.40, 0.20, 0.38, 81),
           ("instruct", "strategyqa"): (0.76, 0.66, 0.56, 50),
           ("thinking", "gsm8k"): (0.40, 0.14, 0.38, 89),
           ("thinking", "strategyqa"): (0.78, 0.56, 0.62, 50)}
    cuda = load_cuda()
    for (model, d), (p_cot, p_no, p_neu, p_mech) in pub.items():
        s = cuda[(cuda.model == model) & (cuda.dataset == d)]
        for cond, p in (("explicit_cot", p_cot), ("explicit_no_cot", p_no),
                        ("neutral_strict", p_neu)):
            acc = s[s.condition == cond].correct.mean()
            check("tab:sqa-floor", f"{model} {d} {cond} acc", acc, p,
                  tol=TOL_ACC, fmt="{:.2f}")
        check("tab:sqa-floor", f"{model} {d} mech defined",
              float(s.mechanistic_sensitivity.notna().sum()), float(p_mech),
              tol=0, fmt="{:.0f}")


def degenerate_pole():
    pub = {("CUDA", "instruct"): "223 / 372 / 715 | 6 / 6 / 6 | 137 / 254 / 562",
           ("CUDA", "thinking"): "808 / 1908 / 4466 | 6 / 6 / 6 | 126 / 1012 / 3615",
           ("MLX", "instruct"): "218 / 374 / 747 | 5 / 5 / 5 | 118 / 220 / 562",
           ("MLX", "thinking"): "898 / 1806 / 4962 | 5 / 5 / 5 | 115 / 1057 / 3086"}
    for arm, df, _ in _arms():
        for model in ("instruct", "thinking"):
            s = df[(df.model == model) & (df.dataset == "strategyqa")]
            cells = []
            for c in ("explicit_cot", "explicit_no_cot", "neutral_strict"):
                v = s[s.condition == c].n_gen_tokens.dropna()
                cells.append(" / ".join(f"{np.percentile(v, q):.0f}"
                                        for q in (5, 50, 95)) if len(v) else "NA")
            check_str("tab:degenerate-pole", f"{arm} {model}",
                      " | ".join(cells), pub[(arm, model)])


SECTIONS = {"main-hcds": main_hcds, "negcontrol": negcontrol, "sqa-hcds": sqa_hcds,
            "neutral-design": neutral_design, "sqa-floor": sqa_floor,
            "degenerate-pole": degenerate_pole}


def main():
    which = sys.argv[1:] or list(SECTIONS)
    for w in which:
        if w not in SECTIONS:
            sys.exit(f"unknown section {w!r}; choose from {list(SECTIONS)}")
        SECTIONS[w]()

    width = max(len(r[1]) for r in _results) + 2
    current = None
    for section, name, got, pub, ok in _results:
        if section != current:
            current = section
            print(f"\n{section}")
            print("-" * (width + 34))
        flag = "ok " if ok else "DIFF"
        print(f"  {name:<{width}} computed {got:>34}   paper {pub:>34}  {flag}"
              if len(got) > 12 else
              f"  {name:<{width}} computed {got:>9}   paper {pub:>9}  {flag}")

    n_ok = sum(1 for r in _results if r[4])
    n = len(_results)
    print(f"\n{n_ok}/{n} values match the published paper.")
    if n_ok != n:
        print("Differences above are printed with both values so they can be inspected.")
    return 0 if n_ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
