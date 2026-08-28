import subprocess, sys, time, json
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "accelerate"], check=True)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen3-4B-Instruct-2507"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")
model.eval()

prompt = tok.apply_chat_template(
    [{"role": "system", "content": "You are a helpful assistant."},
     {"role": "user", "content": "Explain, step by step, how photosynthesis converts light energy into chemical energy. Be thorough."}],
    tokenize=False, add_generation_prompt=True,
)
ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)

# warmup (excluded from timing -- absorbs CUDA kernel compilation / cache warmup)
with torch.no_grad():
    model.generate(ids, max_new_tokens=16, do_sample=False)
torch.cuda.synchronize()

N_TOK = 512
t0 = time.time()
with torch.no_grad():
    out = model.generate(ids, max_new_tokens=N_TOK, do_sample=False)
torch.cuda.synchronize()
elapsed = time.time() - t0
n_gen = out.shape[1] - ids.shape[1]

result = dict(
    gpu_name=torch.cuda.get_device_name(0),
    n_gen_tokens=n_gen,
    elapsed_s=elapsed,
    tokens_per_sec=n_gen / elapsed,
    sec_per_token=elapsed / n_gen,
)
print("BENCHMARK_RESULT " + json.dumps(result), flush=True)
