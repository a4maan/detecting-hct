import sys, json
sys.path.insert(0, "/content")
sys.modules.pop("hcds_calibration_pipeline", None)
sys.modules.pop("mech_gradient_pipeline", None)
import hcds_calibration_pipeline as hcp
import mech_gradient_pipeline as mgp

with open("/content/gsm8k_50.json") as f:
    questions = json.load(f)
with open("/content/gsm8k_50_paraphrases.json") as f:
    para_data = json.load(f)

import os
os.makedirs("/content/out_fix", exist_ok=True)

# Thinking q27 explicit_cot hit the 3072 cap -- redo the whole question at 6144
print("Loading Thinking model...", flush=True)
model, tokenizer = mgp.load_model_and_tokenizer("thinking")
qi = 27
ex = questions[qi]
paras = para_data[qi]["paraphrases"]
assert para_data[qi]["question"] == ex["question"]
hcp.process_question(
    model, tokenizer, qi, ex["question"], ex["answer"], paras,
    layer_idx=18, site="residual", max_new_tokens=6144,
    model_key="thinking", dataset_key="gsm8k", out_dir="/content/out_fix",
)
print("Thinking q27 redone", flush=True)

del model
import torch
torch.cuda.empty_cache()

# Instruct q48 neutral_strict hit the 1024 cap -- redo the whole question at 2048
print("Loading Instruct model...", flush=True)
model, tokenizer = mgp.load_model_and_tokenizer("instruct")
qi = 48
ex = questions[qi]
paras = para_data[qi]["paraphrases"]
assert para_data[qi]["question"] == ex["question"]
hcp.process_question(
    model, tokenizer, qi, ex["question"], ex["answer"], paras,
    layer_idx=18, site="residual", max_new_tokens=2048,
    model_key="instruct", dataset_key="gsm8k", out_dir="/content/out_fix",
)
print("Instruct q48 redone", flush=True)
print("GSM8K_FIX_DONE", flush=True)
