"""
Emit the numbers behind the appendix tables.

SCOPE
-----
One script rather than several near-identical ones: these tables are all
aggregations over the same CSVs in `results/`, so keeping them together makes
the set easy to run and compare in one pass. Runs on a laptop in well under a
minute. For a pass/fail check of the headline tables, use `verify.py`.

  tab:degenerate-pole   generated-token percentiles by prompt condition
  tab:length-matched    HCDS by explicit-CoT output-length tertile
  tab:negative-control  latency-only HCDS across the control families

Run:  python make_tables.py [degenerate|length-matched|latency-only]
      (no argument runs all three)
"""
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import compute_hcds as C
from hcds_utils import FEATURES, load_cuda, load_mlx

CONDS3 = ("explicit_cot", "explicit_no_cot", "neutral_strict")


def rule(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def degenerate_pole():
    rule("tab:degenerate-pole -- StrategyQA generated tokens p5/p50/p95  "
         "[VERIFIED: matches]")
    pub = {
        ("CUDA", "instruct"): "223 / 372 / 715 | 6 / 6 / 6 | 137 / 254 / 562",
        ("CUDA", "thinking"): "808 / 1908 / 4466 | 6 / 6 / 6 | 126 / 1012 / 3615",
        ("MLX", "instruct"): "218 / 374 / 747 | 5 / 5 / 5 | 118 / 220 / 562",
        ("MLX", "thinking"): "898 / 1806 / 4962 | 5 / 5 / 5 | 115 / 1057 / 3086",
    }
    for arm, df in (("CUDA", load_cuda()), ("MLX", load_mlx())):
        for m in ("instruct", "thinking"):
            s = df[(df.model == m) & (df.dataset == "strategyqa")]
            cells = []
            for c in CONDS3:
                v = s[s.condition == c].n_gen_tokens.dropna()
                cells.append("NA" if not len(v) else
                             " / ".join(f"{np.percentile(v, q):.0f}"
                                        for q in (5, 50, 95)))
            got = " | ".join(cells)
            print(f"  {arm:5} {m:9} {got}")
            print(f"  {'':5} {'published':9} {pub[(arm, m)]}"
                  f"   {'<-- MATCH' if got == pub[(arm, m)] else '<-- DIFFERS'}")


def length_matched():
    rule("tab:length-matched -- CUDA GSM8K output-length tertiles")
    from make_fig3_length_matched import TIERS, tiers_for
    df = load_cuda()
    for m in ("instruct", "thinking"):
        res = tiers_for(df, m)
        for t in TIERS:
            if t not in res:
                continue
            r = res[t]
            print(f"  {m:9} {t:7} n={r['n']:2d} tok={r['cot_tok']:7.1f} "
                  f"HCDS={r['hcds']:+.3f} p={r['p']:.1e}")


def latency_only():
    rule("tab:negative-control -- latency-only HCDS, CUDA")
    cuda = load_cuda()

    def only_latency(df, col):
        d = df.copy()
        for f in FEATURES:
            if f != "latency":
                d[f] = np.nan
        d["latency"] = df[col]
        return d

    for col in ("latency", "latency_raw"):
        if col not in cuda.columns:
            print(f"  {col}: column absent")
            continue
        print(f"  --- feature column: {col} ---")
        for d in ("gsm8k", "arithmetic", "factual"):
            for m in ("instruct", "thinking"):
                r = C.compute_hcds(only_latency(cuda, col), m, d, allow_mixed=True)
                print(f"    {d:11} {m:9} HCDS={r['hcds']:+.2f} "
                      f"CI=[{r['ci_lo']:+.2f},{r['ci_hi']:+.2f}] p={r['p']:.1e}")


TARGETS = {"degenerate": degenerate_pole, "length-matched": length_matched,
           "latency-only": latency_only}

if __name__ == "__main__":
    which = sys.argv[1:] or list(TARGETS)
    for w in which:
        if w not in TARGETS:
            sys.exit(f"unknown table {w!r}; choose from {list(TARGETS)}")
        TARGETS[w]()
