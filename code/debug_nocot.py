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
prompt = hcp.build_prompt(tokenizer, q, "explicit_no_cot", "thinking")
print("PROMPT_REPR:", repr(prompt[-200:]), flush=True)
gen = hcp.generate_with_entropy(model, tokenizer, prompt, 300)
print("N_TOK:", gen["n_tok"], flush=True)
print("FULL_TEXT_REPR:", repr(gen["text"]), flush=True)
print("DBG_DONE", flush=True)
