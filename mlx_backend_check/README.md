# MLX Backend Check

## Purpose

This validates whether the paper's HCDS (Hidden Chain-of-Thought Detection
Score) pipeline produces consistent results across backends — MLX (Apple
Silicon) vs. PyTorch/CUDA. A parallel PyTorch/CUDA replication of this
project's calibration pipeline found several bugs in the original
methodology (a no-CoT suppression confound, and a token-cap truncation
issue on the Thinking model) and, after fixing them, produced HCDS numbers
that diverge from the paper's originally-reported figures in both
magnitude and, on some negative controls, sign.

It is not yet known whether that divergence is a genuine effect of the
methodology fixes, or an artifact of running on a different backend
(different kernels, different floating-point accumulation, which can
compound over long autoregressive generations even from identical model
weights). This script produces a small, independently-computed MLX-side
dataset to compare directly against the equivalent CUDA-side data, which is
the only way to tell those two explanations apart.

## What this script does

Runs the same 3-prompt-condition comparison (`explicit_cot`,
`explicit_no_cot`, `neutral_strict`) used throughout the paper, on:

- **Both models**: `Qwen3-4B-Instruct-2507`, `Qwen3-4B-Thinking-2507`
- **Four datasets**, n=10 questions each (embedded in the script, no
  external data files needed): arithmetic (negative control), factual
  lookup (negative control), GSM8K (real reasoning), StrategyQA (real
  reasoning, implicit multi-hop)
- **5 of the 6 HCDS features**: latency, entropy_mean, entropy_slope,
  paraphrase_consistency, perturbation_sensitivity. The 6th,
  `mechanistic_sensitivity`, needs gradient-attribution + activation-
  suppression hooks that are PyTorch-specific to build and is intentionally
  out of scope here — left blank in the output.

For the Thinking model, `explicit_no_cot` and `neutral_strict` get a
forced-closure prefill (fabricated "I've finished thinking" + `</think>`)
before generation, because Thinking has no promptable non-reasoning mode
and otherwise ignores instructions to skip its reasoning. This matches the
CUDA-side pipeline exactly.

## Prerequisites

- A Mac with Apple Silicon (M-series).
- Python 3.9+. `mlx-lm` is installed automatically by the script if
  missing — no manual setup required.
- Network access to Hugging Face / the MLX model hub (models are
  downloaded on first run).

## How to run

```bash
python3 run_mlx_backend_check.py
```

Runs to completion unattended. No arguments, no interactive prompts.

**Expected runtime**: on the order of a few hours, dominated by the
Thinking model (long generations, up to 6144 tokens on StrategyQA/GSM8K).
Instruct is much faster. Exact time depends on your specific hardware.

**Checkpointing**: each question writes its own CSV immediately after
completion, into `mlx_calib_out/`. If the script is interrupted and
restarted, it automatically skips any question that already has a CSV, and
resumes where it left off — safe to stop and re-run.

## If model loading fails

The script defaults to:

```python
MODEL_IDS = {
    "instruct": "mlx-community/Qwen3-4B-Instruct-2507-8bit",
    "thinking": "mlx-community/Qwen3-4B-Thinking-2507-8bit",
}
```

Set to 8-bit deliberately, not fp16/bf16: the paper's own hyperparameters
table records its original backend as `MLX 8-bit (Qwen3-4B-*-MLX-8bit)`.
Matching that precision means this check isolates backend as the variable
relative to the paper's published numbers — fp16 would add a second,
uncontrolled confound (quantization) on top of the backend difference.
Note this does not fully clean the comparison against the
PyTorch/CUDA data, which was run at bf16, not 8-bit — a fully isolated
comparison would need both backends at both precisions, which is out of
scope here.

If loading fails, or if this project originally used a different MLX
conversion (e.g. a local one made with `mlx_lm.convert`), edit `MODEL_IDS`
at the top of the script to point at the correct model ID or local path,
then re-run — checkpointing means nothing already completed is lost.

## Output

`mlx_calib_out/mlx_calib_{model}_{dataset}_q{qi}.csv` — one file per
(model, dataset, question), same column schema as the CUDA pipeline's
output (`qi, model, dataset, condition, correct, latency, entropy_mean,
entropy_slope, paraphrase_consistency, perturbation_sensitivity,
mechanistic_sensitivity, n_gen_tokens`), with `mechanistic_sensitivity`
always blank.

Console output also prints per-condition token counts and correctness as
it goes, useful for a quick sanity read before the full run finishes.

## When it's done

1. Confirm the final line printed is `MLX_5FEATURE_CALIBRATION_DONE`.
2. Zip the `mlx_calib_out/` directory.
3. Send the zip back for comparison against the CUDA-side data — HCDS will
   be recomputed from these files (z-scored per model, bootstrap CI,
   one-sample t-test, same as the rest of the project) and compared
   directly against the matching n=10 subset of questions already
   collected on CUDA.

## What a "pass" looks like, and what it doesn't mean

- **If MLX and CUDA numbers agree closely** (similar sign, similar
  magnitude) on both the negative controls and the real-reasoning
  datasets: strong evidence the methodology fixes are producing a genuine
  effect, not backend noise. Safe to treat the CUDA-side corrected numbers
  as trustworthy going forward.
- **If they diverge**: that's not a failure of this script — it's the
  actual finding. It would mean backend/implementation choice materially
  affects these results, which is itself worth reporting rather than
  papering over.

Either outcome is useful. Do not tune, retry, or cherry-pick runs to make
the two backends agree — report whatever this script actually produces.
