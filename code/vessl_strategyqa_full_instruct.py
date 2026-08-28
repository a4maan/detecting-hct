import sys, json, traceback, time
sys.path.insert(0, "/data/mech")
import mech_gradient_pipeline as mgp
import hcds_calibration_pipeline as hcp

DATA_DIR = "/data/mech"
OUT_DIR = "/data/mech/results_vessl_final"
import os
os.makedirs(OUT_DIR, exist_ok=True)

MAX_NEW_TOKENS = 2048
# Double the 1024 used for arithmetic/factual/gsm8k -- StrategyQA is a new,
# harder domain for Instruct too, and 1024 already got hit once (1/50) on
# GSM8K's neutral condition, so some headroom is warranted here.

print("Loading Instruct model...", flush=True)
model, tokenizer = mgp.load_model_and_tokenizer("instruct")

with open(f"{DATA_DIR}/strategyqa_50.json") as f:
    questions = json.load(f)
with open(f"{DATA_DIR}/strategyqa_50_paraphrases.json") as f:
    para_data = json.load(f)

for qi in range(50):
    out_path = os.path.join(OUT_DIR, f"calib_instruct_strategyqa_q{qi}.csv")
    if os.path.exists(out_path):
        print(f"[strategyqa q{qi}] already done, skipping", flush=True)
        continue
    try:
        t_q = time.time()
        ex = questions[qi]
        paras = para_data[qi]["paraphrases"]
        assert para_data[qi]["question"] == ex["question"]
        hcp.process_question(
            model, tokenizer, qi, ex["question"], ex["answer"], paras,
            layer_idx=18, site="residual", max_new_tokens=MAX_NEW_TOKENS,
            model_key="instruct", dataset_key="strategyqa", out_dir=OUT_DIR,
        )
        print(f"[strategyqa q{qi}] SAVED ({time.time()-t_q:.1f}s)", flush=True)
    except Exception:
        print(f"[strategyqa q{qi}] FAILED:", flush=True)
        traceback.print_exc()

print("VESSL_STRATEGYQA_INSTRUCT_DONE", flush=True)
