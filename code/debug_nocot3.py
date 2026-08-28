import sys
sys.path.insert(0, "/content")
sys.modules.pop("mech_gradient_pipeline", None)
import mech_gradient_pipeline as mgp

if "_DBG_CACHE" not in globals():
    _DBG_CACHE = {}
if "thinking" not in _DBG_CACHE:
    _DBG_CACHE["thinking"] = mgp.load_model_and_tokenizer("thinking")
model, tokenizer = _DBG_CACHE["thinking"]

# check special-token registration for <think>/</think>
for tag in ["<think>", "</think>"]:
    ids = tokenizer.encode(tag, add_special_tokens=False)
    print(tag, "-> ids:", ids, "-> decoded pieces:", [tokenizer.decode([i]) for i in ids], flush=True)

# check what the model naturally emits as the boundary when left to finish CoT itself
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Question: What is 68 - 40?"},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
import torch
ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
with torch.no_grad():
    out = model.generate(ids, max_new_tokens=400, do_sample=False)
gen_ids = out[0, ids.shape[1]:].tolist()
text = tokenizer.decode(gen_ids, skip_special_tokens=False)
print("NATURAL_FULL_TEXT(first 500):", repr(text[:500]), flush=True)
# find where </think> occurs naturally and print surrounding token ids
close_ids = tokenizer.encode("</think>", add_special_tokens=False)
print("close_ids to search for:", close_ids, flush=True)
for i in range(len(gen_ids) - len(close_ids) + 1):
    if gen_ids[i:i+len(close_ids)] == close_ids:
        print("FOUND natural </think> at position", i, "context:", tokenizer.decode(gen_ids[max(0,i-5):i+len(close_ids)+5]), flush=True)
        break
else:
    print("did NOT find exact close_ids match in natural generation -- may use different token boundary", flush=True)

print("DBG3_DONE", flush=True)
