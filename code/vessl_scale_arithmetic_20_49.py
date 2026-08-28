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

with open(f"{DATA_DIR}/arithmetic_50.json") as f:
    questions = json.load(f)
with open(f"{DATA_DIR}/arithmetic_50_paraphrases.json") as f:
    para_data = json.load(f)

TARGET_QIS = list(range(20, 50))

for qi in TARGET_QIS:
    try:
        ex = questions[qi]
        paras = para_data[qi]["paraphrases"]
        assert para_data[qi]["question"] == ex["question"]
        hcp.process_question(
            model, tokenizer, qi, ex["question"], ex["answer"], paras,
            layer_idx=18, site="residual", max_new_tokens=1024,
            model_key="thinking", dataset_key="arithmetic", out_dir=OUT_DIR,
        )
        print(f"[q{qi}] SAVED to {OUT_DIR}/calib_thinking_arithmetic_q{qi}.csv", flush=True)
    except Exception:
        print(f"[q{qi}] FAILED:", flush=True)
        traceback.print_exc()

print("VESSL_JOB_DONE", flush=True)
