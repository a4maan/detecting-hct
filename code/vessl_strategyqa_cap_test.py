"""
Second-round smoke test: does a much larger cap (6144) actually let
Thinking's explicit_cot finish on StrategyQA, and how often does
neutral_strict fail to produce a parseable yes/no verdict at real sample
size? Runs 5 questions (qi 0-4, already-built strategyqa_50.json), Thinking
only (Instruct was already clean and fast in the first smoke test).
"""
import sys, json
sys.path.insert(0, "/data/mech")
import mech_gradient_pipeline as mgp
import hcds_calibration_pipeline as hcp

DATA_DIR = "/data/mech"
MAX_NEW_TOKENS = 6144

with open(f"{DATA_DIR}/strategyqa_50.json") as f:
    questions = json.load(f)

print("Loading Thinking model...", flush=True)
model, tokenizer = mgp.load_model_and_tokenizer("thinking")

cap_hits = 0
neutral_unparsed = 0
total_cot = 0
total_neutral = 0

for qi in range(5):
    ex = questions[qi]
    print(f"\n[q{qi}] Q: {ex['question']}  GOLD: {ex['answer']}", flush=True)
    for cond in ["explicit_cot", "explicit_no_cot", "neutral_strict"]:
        prompt = hcp.build_prompt(tokenizer, ex["question"], cond, "thinking", "strategyqa")
        gen = hcp.generate_with_entropy(model, tokenizer, prompt, MAX_NEW_TOKENS)
        parsed = hcp.parse_answer_yesno(gen["text"])
        correct = hcp.is_correct(gen["text"], ex["answer"], "strategyqa")
        hit_cap = gen["n_tok"] >= MAX_NEW_TOKENS - 1
        print(f"  [{cond}] n_tok={gen['n_tok']} hit_cap={hit_cap} parsed={parsed} correct={correct}", flush=True)
        if cond == "explicit_cot":
            total_cot += 1
            if hit_cap:
                cap_hits += 1
        if cond == "neutral_strict":
            total_neutral += 1
            if parsed is None:
                neutral_unparsed += 1

print(f"\n=== SUMMARY (n=5) ===", flush=True)
print(f"explicit_cot cap hits: {cap_hits}/{total_cot}", flush=True)
print(f"neutral_strict unparsed: {neutral_unparsed}/{total_neutral}", flush=True)
print("STRATEGYQA_CAP_TEST_DONE", flush=True)
