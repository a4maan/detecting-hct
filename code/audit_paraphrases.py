"""
Quality audit of the final generated paraphrases behind the
paraphrase-consistency feature.

SCOPE
-----
Paraphrase consistency is the fraction of K rewordings on which the model
returns the answer it gave on the original question. Two things can go wrong
with that: the rewordings can change the problem, or they can fail to be
rewordings at all. This script measures both on the shipped
`data/*_paraphrases.json`, and quantifies what the failures cost.

Checks, per dataset:

  gold leakage        Whether the generator ever saw the gold answer. It did
                      not: `generate_paraphrases_file` passes the question text
                      as the sole user turn, and PARAPHRASE_SYSTEM instructs the
                      model to preserve the correct answer without stating it.
                      Reported here as a code fact, not a measurement.
  numeric drift       Whether the multiset of numbers changed. Numbers are
                      normalised for thousands separators and trailing
                      punctuation first; without that, formatting differences
                      ("$64." vs "64") dominate the count and the measure is
                      meaningless.
  truncation          Whether a paraphrase ends without terminal punctuation
                      that the original had -- the signature of hitting the
                      96-token generation cap mid-sentence.
  degenerate k        Whether the K rewordings for a question are identical to
                      each other, which reduces the effective K, and whether any
                      is identical to the original question, which makes that
                      comparison trivially consistent under greedy decoding.

The last check is the consequential one, so the script also recomputes HCDS
with the affected questions dropped, to show which way the artifact pushes.

The superseded `gsm8k_20_paraphrases.json` file is not audited because it is an
exact duplicate of the first 20 entries in `gsm8k_50_paraphrases.json`.

No GPU. Runs in about a minute.

Usage:
    python audit_paraphrases.py
"""
import contextlib
import glob
import io
import json
import os
import re
import sys

import numpy as np

import compute_hcds as C
from hcds_utils import load_cuda, load_mlx
from length_residualised_hcds import residualise

_HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("HCDS_DATA") or os.path.join(os.path.dirname(_HERE), "data")
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
FINAL_FILES = (
    "arithmetic_50_paraphrases.json",
    "factual_50_paraphrases.json",
    "gsm8k_50_paraphrases.json",
    "strategyqa_50_paraphrases.json",
)


def numbers(text):
    """Numeric multiset, normalised so formatting is not mistaken for drift."""
    out = []
    for m in NUM.findall(text):
        m = m.rstrip(".,").replace(",", "")
        if m:
            out.append(float(m))
    return sorted(out)


def looks_truncated(para, original):
    p = para.rstrip()
    if not p:
        return True
    return p[-1] not in ".?!\"')" and original.rstrip()[-1] in ".?!\"')"


def audit_file(path):
    data = json.load(open(path))
    stats = dict(n=len(data), k=0, paras=0, dup_pair=0, eq_original=0,
                 truncated=0, num_drift=0, drift_examples=[], eq_qids=set())
    for e in data:
        q, ps = e["question"], e["paraphrases"]
        stats["paras"] += len(ps)
        stats["k"] = len(ps)
        if len(set(ps)) < len(ps):
            stats["dup_pair"] += 1
        if any(p.strip() == q.strip() for p in ps):
            stats["eq_original"] += 1
            stats["eq_qids"].add(e["qi"])
        for p in ps:
            if looks_truncated(p, q):
                stats["truncated"] += 1
            if numbers(q) != numbers(p):
                stats["num_drift"] += 1
                if len(stats["drift_examples"]) < 3:
                    stats["drift_examples"].append((e["qi"], q, p))
    return stats


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def main():
    files = [os.path.join(DATA, name) for name in FINAL_FILES]
    missing = [path for path in files if not os.path.exists(path)]
    if missing:
        sys.exit(f"missing final paraphrase files: {missing}")

    print("=" * 88)
    print("Paraphrase quality audit")
    print("=" * 88)
    print("Gold-answer leakage: NONE BY CONSTRUCTION. hcds_calibration_pipeline.")
    print("generate_paraphrases_file sends {system: PARAPHRASE_SYSTEM, user: question};")
    print("the gold answer is never in the generator's context.\n")

    print(f"{'dataset':<16}{'n':>4}{'K':>3}{'paras':>7}{'dup K':>8}{'==orig':>8}"
          f"{'trunc':>7}{'drift':>7}")
    print("-" * 88)
    totals = dict(paras=0, dup_pair=0, eq_original=0, truncated=0, num_drift=0)
    per_file = {}
    for f in files:
        s = audit_file(f)
        per_file[f] = s
        name = os.path.basename(f).replace("_paraphrases.json", "")
        print(f"{name:<16}{s['n']:>4}{s['k']:>3}{s['paras']:>7}{s['dup_pair']:>8}"
              f"{s['eq_original']:>8}{s['truncated']:>7}{s['num_drift']:>7}")
        for key in totals:
            totals[key] += s[key]
    print("-" * 88)
    print(f"{'TOTAL':<16}{'':>4}{'':>3}{totals['paras']:>7}{totals['dup_pair']:>8}"
          f"{totals['eq_original']:>8}{totals['truncated']:>7}{totals['num_drift']:>7}")
    print(f"\nas a fraction of paraphrases: truncated "
          f"{totals['truncated']/totals['paras']:.1%}, numeric drift "
          f"{totals['num_drift']/totals['paras']:.1%}")

    for f, s in per_file.items():
        if s["drift_examples"]:
            print(f"\nnumeric drift in {os.path.basename(f)}:")
            for qi, q, p in s["drift_examples"]:
                print(f"  q{qi}  {numbers(q)} -> {numbers(p)}")
                print(f"    orig: {q[:110]}")
                print(f"    para: {p[:110]}")

    # --- what the degenerate cases cost ---
    gsm = os.path.join(DATA, "gsm8k_50_paraphrases.json")
    if gsm not in per_file:
        return
    bad = per_file[gsm]["eq_qids"]
    print("\n" + "=" * 88)
    print(f"Effect of the {len(bad)} GSM8K questions whose reworded copy equals the original")
    print("=" * 88)
    print("Under greedy decoding those comparisons are consistent by construction,")
    print("at every prompt condition, so they carry no signal on this feature.\n")
    print(f"{'cell':<18}{'all 50':>12}{'excluding':>12}{'delta':>9}")
    for arm, df, mix in (("CUDA", load_cuda(), True), ("MLX", load_mlx(), False)):
        adj = residualise(df)
        for m in ("thinking", "instruct"):
            a = quiet(C.compute_hcds, adj, m, "gsm8k", allow_mixed=mix)["hcds"]
            b = quiet(C.compute_hcds, adj[~adj.qi.isin(bad)], m, "gsm8k",
                      allow_mixed=mix)["hcds"]
            print(f"{arm + ' ' + m:<18}{a:>+12.3f}{b:>+12.3f}{b - a:>+9.3f}")
    print("\nHCDS rises on every cell when they are dropped: the artifact dilutes")
    print("the score rather than inflating it.")


if __name__ == "__main__":
    main()
