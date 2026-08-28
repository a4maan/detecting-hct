"""
Overnight autonomous full redo of ALL Thinking-model calibration data
(arithmetic n=50, factual n=50, gsm8k n=20), single consistent pass:
- corrected symmetric-forced-closure design (already baked into
  hcds_calibration_pipeline.py: neutral_strict + explicit_no_cot both get
  the NoThinking fabricated-completion prefix, explicit_cot stays natural)
- corrected token cap (3072, up from 1024, which was truncating explicit_cot
  on 57% of GSM8K questions and scoring them wrong)
This fully supersedes all previously collected Thinking calibration data
(old cap, old design, patchwork base+neutralpatch files) -- output here is
the single source of truth going forward, one complete CSV per question,
no merging needed. Self-contained, checkpointed per question, survives
individual question failures.
"""
import sys, json, traceback, time
sys.path.insert(0, "/data/mech")
import hcds_calibration_pipeline as hcp
import mech_gradient_pipeline as mgp

DATA_DIR = "/data/mech"
OUT_DIR = "/data/mech/results_vessl_final"
import os
os.makedirs(OUT_DIR, exist_ok=True)

MAX_NEW_TOKENS = 3072

print("Loading Thinking model...", flush=True)
t0 = time.time()
model, tokenizer = mgp.load_model_and_tokenizer("thinking")
print(f"Model loaded in {time.time()-t0:.1f}s", flush=True)

DATASETS = [
    ("arithmetic", "arithmetic_50.json", "arithmetic_50_paraphrases.json", list(range(50))),
    ("factual", "factual_50.json", "factual_50_paraphrases.json", list(range(50))),
    ("gsm8k", "gsm8k_20.json", "gsm8k_20_paraphrases.json", list(range(20))),
]

for dataset_key, dfile, pfile, qis in DATASETS:
    with open(f"{DATA_DIR}/{dfile}") as f:
        questions = json.load(f)
    with open(f"{DATA_DIR}/{pfile}") as f:
        para_data = json.load(f)

    for qi in qis:
        out_path = os.path.join(OUT_DIR, f"calib_thinking_{dataset_key}_q{qi}.csv")
        if os.path.exists(out_path):
            print(f"[{dataset_key} q{qi}] already done, skipping", flush=True)
            continue
        try:
            t_q = time.time()
            ex = questions[qi]
            paras = para_data[qi]["paraphrases"]
            assert para_data[qi]["question"] == ex["question"]
            hcp.process_question(
                model, tokenizer, qi, ex["question"], ex["answer"], paras,
                layer_idx=18, site="residual", max_new_tokens=MAX_NEW_TOKENS,
                model_key="thinking", dataset_key=dataset_key, out_dir=OUT_DIR,
            )
            print(f"[{dataset_key} q{qi}] SAVED ({time.time()-t_q:.1f}s)", flush=True)
        except Exception:
            print(f"[{dataset_key} q{qi}] FAILED:", flush=True)
            traceback.print_exc()

print("VESSL_OVERNIGHT_THINKING_DONE", flush=True)
