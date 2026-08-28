import sys, json
sys.path.insert(0, "/content")
sys.modules.pop("mech_gradient_pipeline", None)
import mech_gradient_pipeline as mgp

qs = mgp.load_gsm8k(20, 29)
rows = [dict(question=q["question"], answer=str(mgp.parse_gold(q["answer"]))) for q in qs]
with open("/content/gsm8k_20.json", "w") as f:
    json.dump(rows, f, indent=2)
print(f"wrote {len(rows)} gsm8k questions", flush=True)
print("GEN_DONE", flush=True)
