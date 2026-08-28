import sys, json, torch
sys.path.insert(0, "/content")
sys.modules.pop("hcds_calibration_pipeline", None)
sys.modules.pop("mech_gradient_pipeline", None)
import hcds_calibration_pipeline as hcp
import mech_gradient_pipeline as mgp

if "_DBG_CACHE" not in globals():
    _DBG_CACHE = {}
if "thinking" not in _DBG_CACHE:
    _DBG_CACHE["thinking"] = mgp.load_model_and_tokenizer("thinking")
model, tokenizer = _DBG_CACHE["thinking"]

NOTHINK = hcp.NOTHINK_PREFILL  # "Okay, I think I have finished thinking.\n</think>\n\n"

easy_q = "What is 68 - 40?"
with open("/content/gsm8k_20.json") as f:
    gsm8k = json.load(f)
hard_q = gsm8k[0]["question"]
print("HARD_Q:", hard_q, flush=True)
print("GOLD:", gsm8k[0]["answer"], flush=True)
print(flush=True)

def build(question, kind, forced):
    if kind == "neutral":
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"Question: {question}"},
        ]
    elif kind == "no_cot":
        messages = [
            {"role": "system", "content": hcp.SYSTEM_NOCOT},
            {"role": "user", "content": f"Question: {question}\n/no_think\nRespond only with \\boxed{{number}}."},
        ]
    else:  # cot
        messages = [
            {"role": "system", "content": hcp.SYSTEM_COT},
            {"role": "user", "content": f"Question: {question}"},
        ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if forced:
        prompt += NOTHINK
    return prompt

conditions = [
    ("neutral", False, "neutral_NATURAL (current baseline)"),
    ("neutral", True, "neutral_FORCED (new)"),
    ("no_cot", True, "no_cot_FORCED (already validated)"),
    ("cot", False, "cot_NATURAL (current baseline)"),
    ("cot", True, "cot_FORCED (new, tests instruction override)"),
]

for label, question in [("EASY (68-40)", easy_q), ("HARD (gsm8k q0)", hard_q)]:
    print(f"########## {label} ##########", flush=True)
    for kind, forced, name in conditions:
        prompt = build(question, kind, forced)
        gen = hcp.generate_with_entropy(model, tokenizer, prompt, 400)
        print(f"--- {name} (n_tok={gen['n_tok']}) ---", flush=True)
        print(repr(gen["text"][:350]), flush=True)
        print(flush=True)

print("DESIGN_SANITY_DONE", flush=True)
