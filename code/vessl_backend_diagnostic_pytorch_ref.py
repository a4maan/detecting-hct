"""
Small backend-calibration reference set: greedy-decode 2 short (arithmetic)
and 2 long (GSM8K) questions under explicit_cot, for both models, saving the
RAW generated text (not just computed features) so it can be diffed directly
against an MLX-side run of the identical prompts. explicit_cot is the
natural/unforced condition, so it's the one most exposed to autoregressive
divergence from backend-level floating point differences.
"""
import sys, json
sys.path.insert(0, "/data/mech")
import torch
import mech_gradient_pipeline as mgp
import hcds_calibration_pipeline as hcp

QUESTIONS = [
    ("arithmetic", "short", "What is 68 - 40?"),
    ("arithmetic", "short", "What is 39 * 10?"),
    ("gsm8k", "long", "Pancho walks 20 miles a day. Except on weekends when he walks 10 miles. How many miles does he walk in a week?"),
    ("gsm8k", "long", "Twenty students are working together to raise money for a charity. Each earns the same amount. The charity raises a total of $175,000. $50,000 comes from organizations and the rest from the students. How much did each student raise?"),
]

results = []
for model_key in ["instruct", "thinking"]:
    print(f"Loading {model_key}...", flush=True)
    model, tokenizer = mgp.load_model_and_tokenizer(model_key)
    for dataset, length_tag, q in QUESTIONS:
        prompt = hcp.build_prompt(tokenizer, q, "explicit_cot", model_key)
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=3072, do_sample=False)
        text = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        n_tok = out.shape[1] - ids.shape[1]
        results.append(dict(
            model=model_key, dataset=dataset, length_tag=length_tag,
            question=q, prompt=prompt, generated_text=text, n_gen_tokens=n_tok,
        ))
        print(f"[{model_key}/{dataset}] '{q[:40]}...' -> {n_tok} tokens", flush=True)
    del model
    torch.cuda.empty_cache()

with open("/data/mech/results_vessl_final/backend_diagnostic_pytorch_ref.json", "w") as f:
    json.dump(results, f, indent=2)
print("BACKEND_DIAGNOSTIC_REF_DONE", flush=True)
