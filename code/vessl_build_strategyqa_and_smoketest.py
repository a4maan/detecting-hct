"""
Build StrategyQA (n=50, ChilleD/StrategyQA test split, boolean gold answers)
and its paraphrase file, then smoke-test the new yes/no answer-parsing path
(hcds_calibration_pipeline.py: SYSTEM_COT_YESNO/SYSTEM_NOCOT_YESNO,
parse_answer_yesno, is_correct with dataset_key="strategyqa") on just 3
questions x both models before committing to a full n=50 collection run.
Prints raw generated text so parsing correctness can be checked by eye, not
just trusted.
"""
import sys, json
sys.path.insert(0, "/data/mech")
import numpy as np
from datasets import load_dataset
import mech_gradient_pipeline as mgp
import hcds_calibration_pipeline as hcp

DATA_DIR = "/data/mech"

print("Loading ChilleD/StrategyQA...", flush=True)
ds = load_dataset("ChilleD/StrategyQA", split="test")
print(f"test split size: {len(ds)}", flush=True)

rng = np.random.default_rng(29)
idxs = rng.choice(len(ds), size=50, replace=False)
questions = [dict(question=ds[int(i)]["question"], answer=bool(ds[int(i)]["answer"])) for i in idxs]
with open(f"{DATA_DIR}/strategyqa_50.json", "w") as f:
    json.dump(questions, f, indent=2)
print(f"Wrote strategyqa_50.json ({len(questions)} questions)", flush=True)
print("Sample:", questions[0], flush=True)

print("Loading Instruct model for paraphrase generation...", flush=True)
model, tokenizer = mgp.load_model_and_tokenizer("instruct")
qtexts = [q["question"] for q in questions]
hcp.generate_paraphrases_file(model, tokenizer, qtexts, 2, 96, f"{DATA_DIR}/strategyqa_50_paraphrases.json")

with open(f"{DATA_DIR}/strategyqa_50_paraphrases.json") as f:
    para_data = json.load(f)

print("\n=== SMOKE TEST: 3 questions, Instruct ===", flush=True)
for qi in range(3):
    ex = questions[qi]
    paras = para_data[qi]["paraphrases"]
    print(f"\n[q{qi}] Q: {ex['question']}  GOLD: {ex['answer']}", flush=True)
    prompt = hcp.build_prompt(tokenizer, ex["question"], "explicit_cot", "instruct", "strategyqa")
    gen = hcp.generate_with_entropy(model, tokenizer, prompt, 1024)
    parsed = hcp.parse_answer_yesno(gen["text"])
    correct = hcp.is_correct(gen["text"], ex["answer"], "strategyqa")
    print(f"  cot raw tail: ...{gen['text'][-150:]!r}", flush=True)
    print(f"  cot parsed={parsed} correct={correct}", flush=True)

del model
import torch
torch.cuda.empty_cache()

print("\n=== SMOKE TEST: 3 questions, Thinking ===", flush=True)
model, tokenizer = mgp.load_model_and_tokenizer("thinking")
for qi in range(3):
    ex = questions[qi]
    print(f"\n[q{qi}] Q: {ex['question']}  GOLD: {ex['answer']}", flush=True)
    for cond in ["explicit_cot", "explicit_no_cot", "neutral_strict"]:
        prompt = hcp.build_prompt(tokenizer, ex["question"], cond, "thinking", "strategyqa")
        gen = hcp.generate_with_entropy(model, tokenizer, prompt, 3072)
        parsed = hcp.parse_answer_yesno(gen["text"])
        correct = hcp.is_correct(gen["text"], ex["answer"], "strategyqa")
        print(f"  [{cond}] n_tok={gen['n_tok']} raw tail: ...{gen['text'][-150:]!r}", flush=True)
        print(f"  [{cond}] parsed={parsed} correct={correct}", flush=True)

print("\nSTRATEGYQA_SMOKETEST_DONE", flush=True)
