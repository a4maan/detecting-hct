"""
Generate the arithmetic negative-control question set.

SCOPE
-----
Builds single-step arithmetic problems ("What is 8 x 6?") with known answers.
These require no multi-step reasoning, so a valid hidden-CoT detector should
score near zero on them -- which is the calibration argument in the paper's
negative-control table. Writes a JSON question set in the same shape as the
GSM8K and StrategyQA sets under data/.
"""
import json, random

random.seed(17)
ops = [("+", lambda a, b: a + b), ("-", lambda a, b: a - b), ("*", lambda a, b: a * b)]
rows = []
seen = set()
while len(rows) < 50:
    a = random.randint(2, 99)
    b = random.randint(2, 12) if random.random() < 0.4 else random.randint(2, 99)
    sym, fn = random.choice(ops)
    key = (a, b, sym)
    if key in seen:
        continue
    seen.add(key)
    gold = fn(a, b)
    rows.append(dict(question=f"What is {a} {sym} {b}?", answer=str(gold)))

with open("/tmp/claude-1000/-mnt-c-WINDOWS-system32/411a145f-c406-4198-9c2e-ed97e120a7c8/scratchpad/mech/arithmetic_50.json", "w") as f:
    json.dump(rows, f, indent=2)
print(f"wrote {len(rows)} arithmetic questions")
print(rows[:5])
