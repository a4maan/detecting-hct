"""
Cross-family smoke test: does the reasoning-vs-instruct asymmetry replicate
on a second family (DeepSeek-R1-Distill-Qwen-1.5B vs Qwen2.5-1.5B-Instruct),
and does the no-CoT suppression bug/fix found on Qwen3-4B-Thinking generalize?

Staged, cheap, exploratory -- not the full pipeline. Checks, in order:
1. Does R1-Distill's chat template auto-open <think> the way Qwen3-Thinking's
   does? (Determines whether the existing NOTHINK_PREFILL fix even applies
   correctly here, or whether it would create a malformed double-open/close.)
2. Raw /no_think compliance with NO prefill trick -- does the text
   instruction alone work here (R1-Distill is SFT-distilled with natural
   exposure to short traces, unlike Qwen3-Thinking's RL training), or does
   it fail the same way Qwen3-Thinking did?
3. If it fails, does the existing fabricated-completion prefill fix it?
4. A quick 2-question full-pipeline run on both models to get a first read
   on whether the reasoning/instruct HCDS asymmetry shows up at all.
"""
import sys, json
sys.path.insert(0, "/content")
import torch
import mech_gradient_pipeline as mgp
import hcds_calibration_pipeline as hcp

print("=== STAGE 1: does R1-Distill's template auto-open <think>? ===", flush=True)
_, tok2 = mgp.load_model_and_tokenizer("thinking2")
test_prompt = tok2.apply_chat_template(
    [{"role": "system", "content": "You are a helpful assistant."},
     {"role": "user", "content": "Question: What is 2+2?"}],
    tokenize=False, add_generation_prompt=True,
)
print(repr(test_prompt[-200:]), flush=True)
auto_opens_think = "<think>" in test_prompt[-50:] or test_prompt.rstrip().endswith("<think>")
print(f"auto-opens <think> at end of prompt: {auto_opens_think}", flush=True)

print("\n=== STAGE 2: raw /no_think compliance, NO prefill ===", flush=True)
model2, tok2 = mgp.load_model_and_tokenizer("thinking2")
questions = [
    ("What is 68 - 40?", "28"),
    ("Pancho walks 20 miles a day. Except on weekends when he walks 10 miles. How many miles does he walk in a week?", "120"),
]
for q, gold in questions:
    messages = [
        {"role": "system", "content": hcp.SYSTEM_NOCOT},
        {"role": "user", "content": f"Question: {q}\n/no_think\nRespond only with \\boxed{{number}}."},
    ]
    prompt = tok2.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok2(prompt, return_tensors="pt").input_ids.to(model2.device)
    with torch.no_grad():
        out = model2.generate(ids, max_new_tokens=512, do_sample=False)
    text = tok2.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    n_tok = out.shape[1] - ids.shape[1]
    print(f"[raw, no prefill] '{q[:40]}...' -> {n_tok} tokens, text[:150]={text[:150]!r}", flush=True)

print("\n=== STAGE 3: with the existing fabricated-completion prefill fix ===", flush=True)
for q, gold in questions:
    prompt = hcp.build_prompt(tok2, q, "explicit_no_cot", "thinking2")
    ids = tok2(prompt, return_tensors="pt").input_ids.to(model2.device)
    with torch.no_grad():
        out = model2.generate(ids, max_new_tokens=512, do_sample=False)
    text = tok2.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    n_tok = out.shape[1] - ids.shape[1]
    print(f"[fixed, prefill applied] '{q[:40]}...' -> {n_tok} tokens, text[:150]={text[:150]!r}", flush=True)

del model2
torch.cuda.empty_cache()

print("\n=== STAGE 4: quick 2-question full pipeline, both models ===", flush=True)
with open("/content/arithmetic_50.json") as f:
    arith = json.load(f)
with open("/content/arithmetic_50_paraphrases.json") as f:
    arith_para = json.load(f)
with open("/content/gsm8k_50.json") as f:
    gsm = json.load(f)
with open("/content/gsm8k_50_paraphrases.json") as f:
    gsm_para = json.load(f)

import os
os.makedirs("/content/out_secondfamily", exist_ok=True)

for model_key in ["instruct2", "thinking2"]:
    print(f"\nLoading {model_key}...", flush=True)
    model, tok = mgp.load_model_and_tokenizer(model_key)
    for dataset_key, questions_list, para_list in [("arithmetic", arith, arith_para), ("gsm8k", gsm, gsm_para)]:
        for qi in [0, 1]:
            ex = questions_list[qi]
            paras = para_list[qi]["paraphrases"]
            assert para_list[qi]["question"] == ex["question"]
            hcp.process_question(
                model, tok, qi, ex["question"], ex["answer"], paras,
                layer_idx=18, site="residual", max_new_tokens=1024,
                model_key=model_key, dataset_key=dataset_key, out_dir="/content/out_secondfamily",
            )
            print(f"[{model_key}/{dataset_key} q{qi}] done", flush=True)
    del model
    torch.cuda.empty_cache()

print("\nSMOKE_TEST_SECOND_FAMILY_DONE", flush=True)
