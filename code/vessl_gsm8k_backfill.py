"""
Fresh collection of GSM8K q0-5 for the Thinking model, directly under the
corrected symmetric-forced-closure design (neutral_strict AND explicit_no_cot
both get the NoThinking fabricated-completion prefix; explicit_cot stays
natural). These questions were never backfilled under any design after an
earlier Colab A100 orphaning incident, so there's no stale data to patch --
this collects them fresh in the final design directly.

Self-contained for a VESSL batch job: loads the model once, loops over all
target questions in a single process, writes each question's CSV to the
mounted volume immediately after it completes (checkpointing within the job
since there's no external per-question orchestration here), and catches
per-question exceptions so one bad question doesn't kill the whole run.
"""
import sys, json, traceback
sys.path.insert(0, "/data/mech")
import hcds_calibration_pipeline as hcp
import mech_gradient_pipeline as mgp

DATA_DIR = "/data/mech"
OUT_DIR = "/data/mech/results_vessl"

import os
os.makedirs(OUT_DIR, exist_ok=True)

print("Loading Thinking model...", flush=True)
model, tokenizer = mgp.load_model_and_tokenizer("thinking")

with open(f"{DATA_DIR}/gsm8k_20.json") as f:
    questions = json.load(f)
with open(f"{DATA_DIR}/gsm8k_20_paraphrases.json") as f:
    para_data = json.load(f)

TARGET_QIS = [0, 1, 2, 3, 4, 5]

for qi in TARGET_QIS:
    try:
        ex = questions[qi]
        paras = para_data[qi]["paraphrases"]
        assert para_data[qi]["question"] == ex["question"]
        hcp.process_question(
            model, tokenizer, qi, ex["question"], ex["answer"], paras,
            layer_idx=18, site="residual", max_new_tokens=1024,
            model_key="thinking", dataset_key="gsm8k", out_dir=OUT_DIR,
        )
        print(f"[q{qi}] SAVED to {OUT_DIR}/calib_thinking_gsm8k_q{qi}.csv", flush=True)
    except Exception:
        print(f"[q{qi}] FAILED:", flush=True)
        traceback.print_exc()

print("VESSL_JOB_DONE", flush=True)
