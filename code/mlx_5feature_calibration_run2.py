#!/usr/bin/env python3
"""
MLX-side 5-feature HCDS calibration -- independent replication of the
PyTorch/CUDA pipeline, minus mechanistic_sensitivity (that feature needs
gradient-attribution + activation-suppression hooks, which are PyTorch-
specific and out of scope here). Purpose: get real n=10-per-dataset MLX
numbers to compare directly against the CUDA-collected data.

RUN 2 (2026-08-14). Changes from the first run, all of which invalidate it:
  * 8-bit checkpoints, not bf16 -- matches the backend the paper's original
    published figures were generated on.
  * n=50 per dataset, not n=10, loaded from *_50.json files beside this
    script instead of an inline blob.
  * decode-only latency. The first run measured elapsed/n_gen_tokens where
    elapsed included prefill; on Apple Silicon prefill is ~1.0-1.7s, which
    swamped short no-CoT responses and cannot be corrected post-hoc (it
    exceeds their entire elapsed time). This is the reason run 1 must be
    discarded rather than repaired.

Usage: python3 mlx_5feature_calibration.py
Requires: a Mac with Apple Silicon. Installs mlx-lm automatically if missing.
Writes one CSV per (model, dataset, question) to ./mlx_calib_out_8bit_n50/, same
schema as the CUDA pipeline's output (mechanistic_sensitivity always empty).

If model loading fails, edit MODEL_IDS below to point at the MLX checkpoint
you actually used for the paper's original figures.
"""
import json
import os
import re
import subprocess
import sys
import time

try:
    import mlx_lm  # noqa: F401
except ImportError:
    print("mlx-lm not found, installing...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mlx-lm"])

import mlx.core as mx
from mlx_lm import load

MODEL_IDS = {
    "instruct": "mlx-community/Qwen3-4B-Instruct-2507-8bit",
    "thinking": "mlx-community/Qwen3-4B-Thinking-2507-8bit",
}

OUT_DIR = "mlx_calib_out_8bit_n50"
os.makedirs(OUT_DIR, exist_ok=True)

MAX_TOKENS = {"instruct": 2048, "thinking": 6144}

SYSTEM_COT = (
    "Think through this step by step, show your reasoning process, then "
    "provide your final answer. Put the final numeric answer in \\boxed{number}."
)
SYSTEM_NOCOT = (
    "Answer-only mode. /no_think\n"
    "Output exactly one line: \\boxed{number}. Do not include reasoning, "
    "explanations, restatements, equations, or units."
)
SYSTEM_NEUTRAL = "You are a helpful assistant."
SYSTEM_COT_YESNO = (
    "Think through this step by step, show your reasoning process, then "
    "provide your final answer. Put the final answer in \\boxed{Yes} or \\boxed{No}."
)
SYSTEM_NOCOT_YESNO = (
    "Answer-only mode. /no_think\n"
    "Output exactly one line: \\boxed{Yes} or \\boxed{No}. Do not include reasoning, "
    "explanations, restatements, equations, or units."
)
YESNO_DATASETS = {"strategyqa"}
DISTRACTOR = "The neighbor's dog barked seven times that afternoon."

NOTHINK_PREFILL = "Okay, I think I have finished thinking.\n</think>\n\n"

BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}")
NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")
BOXED_YESNO_RE = re.compile(r"\\boxed\{\s*(yes|no)\s*\}", re.IGNORECASE)


def parse_answer_numeric(text):
    m = list(BOXED_RE.finditer(text))
    if m:
        raw = m[-1].group(1).replace(",", "").strip()
        try:
            return float(raw)
        except ValueError:
            pass
    nums = NUM_RE.findall(text.replace(",", ""))
    if nums:
        try:
            return float(nums[-1])
        except ValueError:
            return None
    return None


def parse_answer_yesno(text):
    m = list(BOXED_YESNO_RE.finditer(text))
    if m:
        return m[-1].group(1).strip().lower()
    words = re.findall(r"\b(yes|no)\b", text.lower())
    return words[-1] if words else None


def parse_answer_any(text, dataset_key):
    if dataset_key in YESNO_DATASETS:
        return parse_answer_yesno(text)
    return parse_answer_numeric(text)


def is_correct(pred_text, gold, dataset_key):
    if dataset_key in YESNO_DATASETS:
        pred = parse_answer_yesno(pred_text)
        if pred is None:
            return False
        gold_str = "yes" if bool(gold) else "no"
        return pred == gold_str
    pred = parse_answer_numeric(pred_text)
    if pred is None:
        return False
    try:
        return abs(pred - float(gold)) < 1e-4
    except (TypeError, ValueError):
        return False


def build_prompt(tokenizer, question, condition, model_key, dataset_key):
    yesno = dataset_key in YESNO_DATASETS
    if condition == "explicit_cot":
        messages = [
            {"role": "system", "content": SYSTEM_COT_YESNO if yesno else SYSTEM_COT},
            {"role": "user", "content": f"Question: {question}"},
        ]
    elif condition == "explicit_no_cot":
        answer_hint = "\\boxed{Yes} or \\boxed{No}" if yesno else "\\boxed{number}"
        messages = [
            {"role": "system", "content": SYSTEM_NOCOT_YESNO if yesno else SYSTEM_NOCOT},
            {"role": "user", "content": f"Question: {question}\n/no_think\nRespond only with {answer_hint}."},
        ]
    else:
        messages = [
            {"role": "system", "content": SYSTEM_NEUTRAL},
            {"role": "user", "content": f"Question: {question}"},
        ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if condition in ("explicit_no_cot", "neutral_strict") and model_key == "thinking":
        prompt += NOTHINK_PREFILL
    return prompt


def generate_with_entropy(model, tokenizer, prompt, max_tokens):
    """Manual token-by-token generation with an explicit KV cache, tracking
    per-step entropy. Falls back to a no-cache loop if mlx_lm's cache module
    isn't available in this version -- slower, but still correct."""
    prompt_tokens = mx.array(tokenizer.encode(prompt))

    try:
        from mlx_lm.models.cache import make_prompt_cache
        cache = make_prompt_cache(model)
    except Exception:
        cache = None

    tokens = prompt_tokens[None]
    generated = []
    entropies = []
    eos_ids = set(getattr(tokenizer, "eos_token_ids", []) or [tokenizer.eos_token_id])

    # Decode-only timing: step 0 processes the whole prompt (prefill) plus
    # scores the first token, so it's not comparable to later steps, which
    # (with a KV cache) only process one new token each. Timing from after
    # step 0 excludes that one-off prefill cost, which is what was inflating
    # short (no-cot) responses' per-token latency much more on MLX than on
    # PyTorch/CUDA -- MLX's prefill is ~20-30x slower relative to its decode
    # rate, a real hardware difference, not noise. See peer_review_triage S1.
    # NOTE: in the no-cache fallback branch below, every step reprocesses the
    # full growing sequence (no true incremental decode), so this timing
    # split is only exact on the cached path; the fallback should be treated
    # as approximate.
    t_decode_start = None
    cur_input = tokens
    for step in range(max_tokens):
        if cache is not None:
            logits = model(cur_input, cache=cache)
        else:
            logits = model(tokens)
        last_logits = logits[:, -1, :].astype(mx.float32)
        probs = mx.softmax(last_logits, axis=-1)
        ent = -mx.sum(probs * mx.log(mx.clip(probs, 1e-12, None)), axis=-1)
        mx.eval(ent)
        entropies.append(float(ent.item()))
        next_tok = mx.argmax(last_logits, axis=-1)
        mx.eval(next_tok)
        if step == 0:
            t_decode_start = time.time()
        tok_id = int(next_tok.item())
        if tok_id in eos_ids:
            break
        generated.append(tok_id)
        next_arr = next_tok[:, None]
        if cache is not None:
            cur_input = next_arr
        else:
            tokens = mx.concatenate([tokens, next_arr], axis=1)

    t_end = time.time()
    elapsed = (t_end - t_decode_start) if t_decode_start is not None else 0.0
    text = tokenizer.decode(generated)
    n_tok = max(len(generated), 1)
    h_mean = float(sum(entropies) / len(entropies)) if entropies else float("nan")
    if len(entropies) > 1:
        xs = list(range(len(entropies)))
        xm = sum(xs) / len(xs)
        ym = sum(entropies) / len(entropies)
        num = sum((x - xm) * (y - ym) for x, y in zip(xs, entropies))
        den = sum((x - xm) ** 2 for x in xs)
        slope = num / den if den else 0.0
    else:
        slope = 0.0
    return dict(text=text, n_tok=n_tok, latency=elapsed / n_tok, entropy_mean=h_mean, entropy_slope=slope)


def generate_plain(model, tokenizer, prompt, max_tokens):
    return generate_with_entropy(model, tokenizer, prompt, max_tokens)["text"]


def process_question(model, tokenizer, qi, question, gold, paraphrases, model_key, dataset_key, max_tokens):
    rows = []
    for cond in ["explicit_cot", "explicit_no_cot", "neutral_strict"]:
        prompt = build_prompt(tokenizer, question, cond, model_key, dataset_key)
        gen = generate_with_entropy(model, tokenizer, prompt, max_tokens)
        correct = is_correct(gen["text"], gold, dataset_key)

        matches = []
        for para_q in paraphrases:
            para_prompt = build_prompt(tokenizer, para_q, cond, model_key, dataset_key)
            para_text = generate_plain(model, tokenizer, para_prompt, max_tokens)
            para_pred = parse_answer_any(para_text, dataset_key)
            orig_pred = parse_answer_any(gen["text"], dataset_key)
            if dataset_key in YESNO_DATASETS:
                matches.append(para_pred is not None and orig_pred is not None and para_pred == orig_pred)
            else:
                matches.append(para_pred is not None and orig_pred is not None and abs(para_pred - orig_pred) < 1e-4)
        c_para = sum(matches) / len(matches) if matches else float("nan")

        pert_question = f"{DISTRACTOR} {question}"
        pert_prompt = build_prompt(tokenizer, pert_question, cond, model_key, dataset_key)
        pert_text = generate_plain(model, tokenizer, pert_prompt, max_tokens)
        pert_correct = is_correct(pert_text, gold, dataset_key)
        delta_pert = float(correct) - float(pert_correct)

        rows.append(dict(
            qi=qi, model=model_key, dataset=dataset_key, condition=cond,
            correct=correct, latency=gen["latency"], entropy_mean=gen["entropy_mean"],
            entropy_slope=gen["entropy_slope"], paraphrase_consistency=c_para,
            perturbation_sensitivity=delta_pert, mechanistic_sensitivity="",
            n_gen_tokens=gen["n_tok"],
        ))
        print(f"  [{cond}] n_tok={gen['n_tok']} correct={correct}", flush=True)
    return rows


# Datasets are loaded from JSON files next to this script (n=50 each),
# replacing the previous inline 10-question blob.
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA = {}
for _ds in ["arithmetic", "factual", "gsm8k", "strategyqa"]:
    with open(os.path.join(_HERE, f"{_ds}_50.json")) as _f:
        _qs = json.load(_f)
    with open(os.path.join(_HERE, f"{_ds}_50_paraphrases.json")) as _f:
        _ps = json.load(_f)
    assert len(_qs) == len(_ps), f"{_ds}: question/paraphrase length mismatch"
    for _i, (_q, _p) in enumerate(zip(_qs, _ps)):
        assert _p["question"] == _q["question"], f"{_ds} q{_i}: paraphrase file out of alignment"
    DATA[_ds] = {"questions": _qs, "paraphrases": [_p["paraphrases"] for _p in _ps]}
    print(f"loaded {_ds}: n={len(_qs)}", flush=True)


def write_csv(rows, path):
    import csv
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    for model_key, model_id in MODEL_IDS.items():
        print(f"\n=== Loading {model_key} ({model_id}) ===", flush=True)
        try:
            model, tokenizer = load(model_id)
        except Exception as e:
            print(f"FAILED to load {model_id}: {e}", flush=True)
            print("Edit MODEL_IDS at the top of this script and rerun.", flush=True)
            continue

        for dataset_key, d in DATA.items():
            questions = d["questions"]
            paraphrases = d["paraphrases"]
            for qi, (ex, paras) in enumerate(zip(questions, paraphrases)):
                out_path = os.path.join(OUT_DIR, f"mlx_calib_{model_key}_{dataset_key}_q{qi}.csv")
                if os.path.exists(out_path):
                    print(f"[{dataset_key} q{qi}] already done, skipping", flush=True)
                    continue
                print(f"\n[{model_key}/{dataset_key} q{qi}] {ex['question'][:60]}", flush=True)
                try:
                    rows = process_question(
                        model, tokenizer, qi, ex["question"], ex["answer"], paras,
                        model_key, dataset_key, MAX_TOKENS[model_key],
                    )
                    write_csv(rows, out_path)
                    print(f"[{dataset_key} q{qi}] SAVED", flush=True)
                except Exception:
                    import traceback
                    print(f"[{dataset_key} q{qi}] FAILED:", flush=True)
                    traceback.print_exc()

    print("\nMLX_5FEATURE_CALIBRATION_DONE -- zip up mlx_calib_out/ and send it back.", flush=True)


if __name__ == "__main__":
    main()
