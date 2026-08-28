import sys, json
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

q = "What is 68 - 40?"
NOTHINK = "\n\n</think>\n\n"

variants = {
    "A_plain_no_instruction": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": f"Question: {q}"},
    ],
    "B_minimal_instruction_no_marker": [
        {"role": "system", "content": "Output only \\boxed{number}."},
        {"role": "user", "content": f"Question: {q}"},
    ],
    "C_current_full_instruction": [
        {"role": "system", "content": hcp.SYSTEM_NOCOT},
        {"role": "user", "content": f"Question: {q}\n/no_think\nRespond only with \\boxed{{number}}."},
    ],
}

for name, messages in variants.items():
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt += NOTHINK
    gen = hcp.generate_with_entropy(model, tokenizer, prompt, 200)
    print(f"=== {name} ===", flush=True)
    print("N_TOK:", gen["n_tok"], flush=True)
    print("TEXT:", repr(gen["text"][:300]), flush=True)
    print(flush=True)

print("DBG2_DONE", flush=True)
