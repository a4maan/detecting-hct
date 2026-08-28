"""
Extend GSM8K from the existing curated n=20 (gsm8k_20.json, built via
mgp.load_gsm8k(20, seed=29) per gen_gsm8k_remote.py) to n=50, matching the
paper's headline Fig 2/3 sample size. Preserves qi 0-19 exactly as already
collected -- only appends 30 new, distinct questions as qi 20-49, so none of
tonight's already-running Thinking calibration data for gsm8k q0-19 is
invalidated. Generates paraphrases (K=2, same method as the existing
datasets) for just the new 30 using the Instruct model, then writes out
gsm8k_50.json / gsm8k_50_paraphrases.json.
"""
import sys, json
sys.path.insert(0, "/data/mech")
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
import mech_gradient_pipeline as mgp
import hcds_calibration_pipeline as hcp

DATA_DIR = "/data/mech"

with open(f"{DATA_DIR}/gsm8k_20.json") as f:
    existing20 = json.load(f)

path = hf_hub_download(repo_id="openai/gsm8k", repo_type="dataset",
                        filename="main/test-00000-of-00001.parquet")
df = pd.read_parquet(path)

rng = np.random.default_rng(29)
orig_idxs = rng.choice(len(df), size=20, replace=False)
reproduced = [dict(question=df.iloc[int(i)]["question"], answer=df.iloc[int(i)]["answer"]) for i in orig_idxs]
assert [q["question"] for q in reproduced] == [q["question"] for q in existing20], \
    "seed=29,n=20 did not reproduce gsm8k_20.json -- ABORTING, do not overwrite"
print("Verified: seed=29 n=20 reproduces gsm8k_20.json exactly.", flush=True)

used = set(int(i) for i in orig_idxs)
rng2 = np.random.default_rng(29 + 1000)
new_rows = []
while len(new_rows) < 30:
    cand = int(rng2.choice(len(df)))
    if cand in used:
        continue
    used.add(cand)
    new_rows.append(dict(question=df.iloc[cand]["question"], answer=df.iloc[cand]["answer"]))

full50 = existing20 + new_rows
with open(f"{DATA_DIR}/gsm8k_50.json", "w") as f:
    json.dump(full50, f, indent=2)
print(f"Wrote gsm8k_50.json ({len(full50)} questions, qi 0-19 unchanged, 20-49 new)", flush=True)

print("Loading Instruct model for paraphrase generation...", flush=True)
model, tokenizer = mgp.load_model_and_tokenizer("instruct")

with open(f"{DATA_DIR}/gsm8k_20_paraphrases.json") as f:
    existing_paras = json.load(f)

new_qtexts = [q["question"] for q in new_rows]
tmp_out = f"{DATA_DIR}/_gsm8k_new30_paraphrases.json"
hcp.generate_paraphrases_file(model, tokenizer, new_qtexts, 2, 96, tmp_out)

with open(tmp_out) as f:
    new_paras_raw = json.load(f)
new_paras = []
for i, entry in enumerate(new_paras_raw):
    new_paras.append(dict(qi=20 + i, question=entry["question"], paraphrases=entry["paraphrases"]))

full_paras = existing_paras + new_paras
with open(f"{DATA_DIR}/gsm8k_50_paraphrases.json", "w") as f:
    json.dump(full_paras, f, indent=2)
print(f"Wrote gsm8k_50_paraphrases.json ({len(full_paras)} entries)", flush=True)
print("GSM8K_50_BUILD_DONE", flush=True)
