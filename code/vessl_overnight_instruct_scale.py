"""
Overnight autonomous scale-up of Instruct calibration data to match
Thinking's n=50 on arithmetic/factual (qi 0-19 already collected and
confirmed clean -- max observed generation length 557 tokens, nowhere near
the 1024 cap, so no redo needed there; this just extends qi 20-49).
GSM8K stays at n=20 for both models (no larger curated set exists).
"""
import sys, json, traceback, time
sys.path.insert(0, "/data/mech")
import hcds_calibration_pipeline as hcp
import mech_gradient_pipeline as mgp

DATA_DIR = "/data/mech"
OUT_DIR = "/data/mech/results_vessl_final"
import os
os.makedirs(OUT_DIR, exist_ok=True)

MAX_NEW_TOKENS = 1024

print("Loading Instruct model...", flush=True)
t0 = time.time()
model, tokenizer = mgp.load_model_and_tokenizer("instruct")
print(f"Model loaded in {time.time()-t0:.1f}s", flush=True)

DATASETS = [
    ("arithmetic", "arithmetic_50.json", "arithmetic_50_paraphrases.json", list(range(20, 50))),
    ("factual", "factual_50.json", "factual_50_paraphrases.json", list(range(20, 50))),
]

for dataset_key, dfile, pfile, qis in DATASETS:
    with open(f"{DATA_DIR}/{dfile}") as f:
        questions = json.load(f)
    with open(f"{DATA_DIR}/{pfile}") as f:
        para_data = json.load(f)

    for qi in qis:
        out_path = os.path.join(OUT_DIR, f"calib_instruct_{dataset_key}_q{qi}.csv")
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
                model_key="instruct", dataset_key=dataset_key, out_dir=OUT_DIR,
            )
            print(f"[{dataset_key} q{qi}] SAVED ({time.time()-t_q:.1f}s)", flush=True)
        except Exception:
            print(f"[{dataset_key} q{qi}] FAILED:", flush=True)
            traceback.print_exc()

print("VESSL_OVERNIGHT_INSTRUCT_DONE", flush=True)
