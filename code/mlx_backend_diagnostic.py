#!/usr/bin/env python3
"""
Backend-calibration diagnostic: run on a Mac with Apple Silicon.

Generates the same 4 questions (2 short/arithmetic, 2 long/GSM8K) on both
Qwen3-4B-Instruct-2507 and Qwen3-4B-Thinking-2507 via MLX, greedy decoding,
under the explicit-CoT prompt -- identical setup to the PyTorch/CUDA
reference already collected. Purpose: check whether short (low autoregressive
divergence risk) generations agree closely across backends while long ones
diverge, which would indicate the mismatch is compounding floating-point
noise under greedy argmax decoding rather than a real implementation bug.

Usage: python3 mlx_backend_diagnostic.py
Requires: a Mac with Apple Silicon. Everything else (mlx-lm) is installed
automatically if missing.

If model loading fails because MODEL_IDS below don't exist on your machine
or the MLX Hub, edit MODEL_IDS to point at whatever MLX-converted checkpoint
you already used to produce the paper's original figures (or a local path
you converted yourself with `mlx_lm.convert`).
"""
import json
import subprocess
import sys

try:
    import mlx_lm  # noqa: F401
except ImportError:
    print("mlx-lm not found, installing...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mlx-lm"])

from mlx_lm import load, generate

MODEL_IDS = {
    "instruct": "mlx-community/Qwen3-4B-Instruct-2507-bf16",
    "thinking": "mlx-community/Qwen3-4B-Thinking-2507-bf16",
}

SYSTEM_COT = (
    "Think through this step by step, show your reasoning process, then "
    "provide your final answer. Put the final numeric answer in \\boxed{number}."
)

QUESTIONS = [
    ("arithmetic", "short", "What is 68 - 40?"),
    ("arithmetic", "short", "What is 39 * 10?"),
    ("gsm8k", "long", "Pancho walks 20 miles a day. Except on weekends when he walks 10 miles. How many miles does he walk in a week?"),
    ("gsm8k", "long", "Twenty students are working together to raise money for a charity. Each earns the same amount. The charity raises a total of $175,000. $50,000 comes from organizations and the rest from the students. How much did each student raise?"),
]

MAX_TOKENS = 3072


def build_prompt(tokenizer, question):
    messages = [
        {"role": "system", "content": SYSTEM_COT},
        {"role": "user", "content": f"Question: {question}"},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def greedy_generate(model, tokenizer, prompt):
    """Works across mlx-lm API versions (temp kwarg vs sampler object)."""
    try:
        from mlx_lm.sample_utils import make_sampler
        sampler = make_sampler(temp=0.0)
        text = generate(
            model, tokenizer, prompt=prompt, max_tokens=MAX_TOKENS,
            sampler=sampler, verbose=False,
        )
    except (ImportError, TypeError):
        text = generate(
            model, tokenizer, prompt=prompt, max_tokens=MAX_TOKENS,
            temp=0.0, verbose=False,
        )
    return text


def main():
    results = []
    for model_key, model_id in MODEL_IDS.items():
        print(f"\nLoading {model_key} ({model_id})...", flush=True)
        try:
            model, tokenizer = load(model_id)
        except Exception as e:
            print(f"FAILED to load {model_id}: {e}", flush=True)
            print("Edit MODEL_IDS at the top of this script to point at the "
                  "correct MLX checkpoint (mlx-community repo or a local "
                  "path from `mlx_lm.convert`) and rerun.", flush=True)
            continue

        for dataset, length_tag, q in QUESTIONS:
            prompt = build_prompt(tokenizer, q)
            text = greedy_generate(model, tokenizer, prompt)
            n_tok = len(tokenizer.encode(text))
            print(f"[{model_key}/{dataset}] '{q[:40]}...' -> {n_tok} tokens", flush=True)
            print(f"    {text[:200]!r}", flush=True)
            results.append(dict(
                model=model_key, dataset=dataset, length_tag=length_tag,
                question=q, prompt=prompt, generated_text=text, n_gen_tokens=n_tok,
            ))

    out_path = "mlx_backend_diagnostic_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path} -- send this file back for comparison.", flush=True)


if __name__ == "__main__":
    main()
