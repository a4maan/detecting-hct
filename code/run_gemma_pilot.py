"""
Gemma-3-4B-it cross-family pilot: runner.

    HARDWARE   1x CUDA GPU, >=24GB (bfloat16, 4B params)
    RUNTIME    ~1-2 h for n=50 x 3 conditions
    COMMAND    python run_gemma_pilot.py --n 50 --out ../results/gemma_pilot
    THEN       python -c "import compute_hcds as C, glob, pandas as pd; \
                 df=pd.concat([pd.read_csv(f) for f in \
                 glob.glob('../results/gemma_pilot/*.csv')]); \
                 print(C.compute_hcds(df,'gemma_instruct','gsm8k',allow_mixed=True))"

SCOPE
-----
Runs the standard six-feature pipeline on Gemma-3-4B-it over GSM8K: the
second-family check the paper reports at unadjusted HCDS +1.54, 95% CI
[1.02, 2.06], n=50, p < 1e-6. Question-matched to `data/gsm8k_50.json` so it
lines up with the Qwen runs question for question.

Follows the protocol as specified in the paper; the pilot's run outputs are not
included in this repository.

The published figure is unadjusted because the original run did not record
per-question generation lengths. This pipeline does record them, so a rerun can
additionally be length-adjusted -- for a like-for-like comparison use
`compute_hcds.compute_hcds` on the raw frame.

Gemma-3-4B has no reasoning-tuned sibling, so only the Instruct-side comparison
is available. The pilot's point is a positive HCDS on a model with a different
architecture, tokenizer and pre-training corpus, directionally consistent with
Qwen3-4B-Instruct (+1.765 unadjusted); the magnitudes are not expected to match.

`google/gemma-3-4b-it` is licence-gated on HuggingFace: accept the licence on
the model page and run `huggingface-cli login` before use.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hcds_utils import RESULTS

# --- fixed protocol constants, matching the main Qwen runs -------------------
GEMMA_MODEL_ID = "google/gemma-3-4b-it"
MODEL_KEY = "gemma_instruct"      # distinct from `instruct` (Qwen) / `instruct2`
DATASET_KEY = "gsm8k"
N_QUESTIONS = 50
MAX_NEW_TOKENS = 1024             # same generation cap as the Qwen GSM8K runs
# The six features are extracted by hcds_calibration_pipeline; the mechanistic
# one needs a layer and a site, and the main runs used layer 0 / residual.
MECH_LAYER_IDX = 0
MECH_SITE = "residual"
# Three prompt conditions, in the order the paper defines them.
CONDITIONS = ("explicit_cot", "explicit_no_cot", "neutral_strict")


def load_model(model_id):
    """Load Gemma in bfloat16 on CUDA, matching the Qwen loading convention."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {model_id} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    return model, tokenizer


def main():
    ap = argparse.ArgumentParser(
        description="Regenerate the Gemma-3-4B-it cross-family pilot.")
    ap.add_argument("--n", type=int, default=N_QUESTIONS)
    ap.add_argument("--model-id", default=GEMMA_MODEL_ID)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--questions", default=None,
                    help="question set JSON; defaults to the same data/gsm8k_50.json "
                         "the Qwen runs used, so the pilot is question-matched")
    ap.add_argument("--out", default=os.path.join(RESULTS, "gemma_pilot"))
    args = ap.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    qs_path = args.questions or os.path.join(repo, "data", "gsm8k_50.json")
    if not os.path.exists(qs_path):
        sys.exit(f"missing question set: {qs_path}")
    with open(qs_path) as fh:
        items = json.load(fh)[:args.n]
    print(f"question set: {qs_path}  (n={len(items)}, question-matched to the "
          f"Qwen GSM8K runs)")

    import hcds_calibration_pipeline as hcp
    import mech_gradient_pipeline as mgp

    model, tokenizer = load_model(args.model_id)
    os.makedirs(args.out, exist_ok=True)

    for qi, item in enumerate(items):
        gold = mgp.parse_gold(item["answer"])
        # process_question extracts all six features across all three prompt
        # conditions and writes one CSV per question into out_dir.
        hcp.process_question(
            model, tokenizer, qi, item["question"], gold,
            paraphrases=item.get("paraphrases", []),
            layer_idx=MECH_LAYER_IDX,
            site=MECH_SITE,
            max_new_tokens=args.max_new_tokens,
            model_key=MODEL_KEY,
            dataset_key=DATASET_KEY,
            out_dir=args.out,
            conditions=list(CONDITIONS),
        )
        print(f"[q{qi}] done", flush=True)

    print(f"\nwrote per-question CSVs to {args.out}")
    print("Published pilot for comparison: unadjusted HCDS +1.54, "
          "95% CI [1.02, 2.06], n=50, p < 1e-6.")
    print("Use compute_hcds.compute_hcds on the RAW frame -- the published "
          "figure is unadjusted, so a length-residualised value is not "
          "the comparable quantity.")


if __name__ == "__main__":
    main()
