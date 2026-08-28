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
model, tokenizer = mgp.load_model_and_tokenizer("thinking")

with open(f"{DATA_DIR}/gsm8k_50.json") as f:
    questions = json.load(f)
with open(f"{DATA_DIR}/gsm8k_50_paraphrases.json") as f:
    para_data = json.load(f)

for qi in range(20, 50):
    out_path = os.path.join(OUT_DIR, f"calib_thinking_gsm8k_q{qi}.csv")
    if os.path.exists(out_path):
        print(f"[gsm8k q{qi}] already done, skipping", flush=True)
        continue
    try:
        t_q = time.time()
        ex = questions[qi]
        paras = para_data[qi]["paraphrases"]
        assert para_data[qi]["question"] == ex["question"]
        hcp.process_question(
            model, tokenizer, qi, ex["question"], ex["answer"], paras,
            layer_idx=18, site="residual", max_new_tokens=MAX_NEW_TOKENS,
            model_key="thinking", dataset_key="gsm8k", out_dir=OUT_DIR,
        )
        print(f"[gsm8k q{qi}] SAVED ({time.time()-t_q:.1f}s)", flush=True)
    except Exception:
        print(f"[gsm8k q{qi}] FAILED:", flush=True)
        traceback.print_exc()

print("VESSL_GSM8K_EXTEND_THINKING_DONE", flush=True)
