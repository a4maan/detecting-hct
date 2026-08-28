"""
GSM8K n=500 extension: runner (paper Section 4 stability check).

    HARDWARE   1x CUDA GPU, >=24GB (bfloat16 Qwen3-4B)
    RUNTIME    ~8-16 h per model for n=500 x 3 conditions
    COMMAND    python run_gsm8k_n500.py --model instruct --n 500 \
                   --out ../results/gsm8k_n500
    THEN       python length_residualised_hcds.py

SCOPE
-----
Runs the standard six-feature pipeline over a 500-question GSM8K sample, the
sample-size stability check the paper reports at +2.375 (unadjusted), and the
basis for the n=500 output-length figure.

Follows the protocol as specified in the paper; the n=500 run outputs are not
included in this repository. The question sample used originally is not
recorded, so this script draws and saves its own, meaning a rerun is
self-consistent rather than identical to the published one. Unlike the original
run, this pipeline records n_gen_tokens per question, so the result can also be
length-adjusted.

The feature extraction itself is hcds_calibration_pipeline; this only builds the
larger question set and drives it.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from hcds_utils import RESULTS

BASELINE_MAX_NEW_TOKENS = 1024      # the cap drawn in the paper's Figure 5


def build_question_set(n, seed, out_path):
    """Sample n GSM8K test questions. The ORIGINAL SAMPLE IS UNKNOWN.

    The surviving n=50 set was built by vessl_build_gsm8k_50.py; the n=500 set
    was never committed, so the sample drawn here will not be the same 500
    questions. Recorded alongside the results so at least this run is
    reproducible going forward.
    """
    from datasets import load_dataset
    ds = load_dataset("gsm8k", "main", split="test").shuffle(seed=seed)
    items = [{"question": r["question"], "answer": r["answer"]}
             for r in ds.select(range(n))]
    with open(out_path, "w") as fh:
        json.dump(items, fh, indent=1)
    print(f"wrote question set: {out_path} (n={n}, seed={seed})")
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=("instruct", "thinking"))
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--max-new-tokens", type=int, default=BASELINE_MAX_NEW_TOKENS)
    ap.add_argument("--out", default=os.path.join(RESULTS, "gsm8k_n500"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    qs_path = os.path.join(args.out, f"gsm8k_{args.n}.json")
    items = (json.load(open(qs_path)) if os.path.exists(qs_path)
             else build_question_set(args.n, args.seed, qs_path))

    import hcds_calibration_pipeline as hcp
    import mech_gradient_pipeline as mgp
    model, tokenizer = mgp.load_model_and_tokenizer(args.model)

    for qi, item in enumerate(items):
        gold = mgp.parse_gold(item["answer"])
        hcp.process_question(
            model, tokenizer, qi, item["question"], gold,
            paraphrases=item.get("paraphrases", []),
            layer_idx=args.__dict__.get("layer_idx", 0), site="residual",
            max_new_tokens=args.max_new_tokens, model_key=args.model,
            dataset_key="gsm8k", out_dir=args.out,
        )
        print(f"[q{qi}] done", flush=True)

    print(f"\nwrote per-question CSVs to {args.out}")
    print("Then: python length_residualised_hcds.py  (note the n=500 run cannot "
          "be length-adjusted unless n_gen_tokens is recorded per question -- it "
          "is, by this pipeline, unlike the original)")


if __name__ == "__main__":
    main()
