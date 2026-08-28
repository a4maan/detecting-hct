import sys, torch
sys.path.insert(0, "/content")
sys.modules.pop("mech_gradient_pipeline", None)
import mech_gradient_pipeline as mgp

if "_DBG_CACHE" not in globals():
    _DBG_CACHE = {}
if "thinking" not in _DBG_CACHE:
    _DBG_CACHE["thinking"] = mgp.load_model_and_tokenizer("thinking")
model, tokenizer = _DBG_CACHE["thinking"]

q = "What is 68 - 40?"
NOTHINK = "\n\n</think>\n\n"
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": f"Question: {q}"},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + NOTHINK
ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

torch.manual_seed(17)
for i in range(6):
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=120, do_sample=True, temperature=0.7, top_p=0.9)
    gen_ids = out[0, ids.shape[1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    print(f"--- sample {i} (n_tok={len(gen_ids)}) ---", flush=True)
    print(repr(text[:200]), flush=True)

print("DBG4_DONE", flush=True)
