"""
Final check before scaling to n=50: run the FULL process_question pipeline
(not just raw generation) on 2 StrategyQA questions for Thinking -- this
exercises paraphrase-consistency matching, perturbation sensitivity, and
mechanistic-feature suppression with dataset_key="strategyqa" for the first
time, all of which were edited but never run end-to-end.
"""
import sys, json
sys.path.insert(0, "/data/mech")
import pandas as pd
import mech_gradient_pipeline as mgp
import hcds_calibration_pipeline as hcp

DATA_DIR = "/data/mech"
OUT_DIR = "/data/mech/results_vessl_final"
import os
os.makedirs(OUT_DIR, exist_ok=True)

with open(f"{DATA_DIR}/strategyqa_50.json") as f:
    questions = json.load(f)
with open(f"{DATA_DIR}/strategyqa_50_paraphrases.json") as f:
    para_data = json.load(f)

print("Loading Thinking model...", flush=True)
model, tokenizer = mgp.load_model_and_tokenizer("thinking")

for qi in range(2):
    ex = questions[qi]
    paras = para_data[qi]["paraphrases"]
    assert para_data[qi]["question"] == ex["question"]
    hcp.process_question(
        model, tokenizer, qi, ex["question"], ex["answer"], paras,
        layer_idx=18, site="residual", max_new_tokens=6144,
        model_key="thinking", dataset_key="strategyqa", out_dir=OUT_DIR,
        out_suffix="_pipelinetest",
    )
    df = pd.read_csv(os.path.join(OUT_DIR, f"calib_thinking_strategyqa_q{qi}_pipelinetest.csv"))
    print(f"\n[q{qi}] full row dump:", flush=True)
    print(df.to_string(), flush=True)

print("STRATEGYQA_FULL_PIPELINE_TEST_DONE", flush=True)
