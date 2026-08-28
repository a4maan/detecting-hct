# Latency feature: contamination, correction, and what is / isn't usable

Status as of 2026-08-14. Written during the NeurIPS revision work, after the
peer-review triage (item S1) turned up a backend-dependent reversal of the
paper's headline asymmetry.

## The bug

Both calibration pipelines computed

    latency = elapsed / n_gen_tokens

where `elapsed` spanned **prefill + decode**. Prefill (processing the prompt)
costs roughly the same regardless of how much text is then generated, but
`n_gen_tokens` swings by two orders of magnitude across conditions — an
`explicit_no_cot` answer can be ~6 tokens, an `explicit_cot` trace several
hundred. So a fixed prefill cost divided by a small token count inflates
short conditions' apparent per-token latency far above the model's real
decode rate, and barely touches long ones.

This is not benign noise. HCDS is a **distance between conditions**, so a
bias that scales with response length sits on precisely the axis the metric
measures.

**Z-scoring does not absorb it.** Z-scoring re-centers and rescales each
(model, dataset) group as a whole; it preserves relative distances *within*
the group. An inflated no-CoT pole stays inflated.

**It is backend-dependent**, which is why it can flip cross-backend
comparisons. Fitted prefill overhead:

| Backend | Model | Prefill est. | Decode rate | R² |
|---|---|---|---|---|
| PyTorch/CUDA | instruct | 0.055 s | 0.0445 s/tok | 0.979 |
| PyTorch/CUDA | thinking | ~0 s (-0.022) | 0.0436 s/tok | 0.999 |
| MLX/Apple Silicon | instruct | 0.960 s | 0.0520 s/tok | 0.964 |
| MLX/Apple Silicon | thinking | 1.656 s | 0.0616 s/tok | 0.944 |

MLX's prefill overhead is ~20-30x PyTorch's relative to its decode rate — a
genuine hardware/runtime difference (unified memory prompt processing), not
measurement noise.

## Two responses to it

### 1. Instrumentation fixed going forward (commit d36f289)

- `hcds_calibration_pipeline.py` (PyTorch): a `StoppingCriteria` timestamps
  its first invocation, which fires just after prefill as the first token is
  scored; `elapsed` is measured from there.
- `mlx_5feature_calibration.py` (MLX): the manual decode loop starts its
  timer after step 0 (which performs prefill + first token).

Data generated after this commit measures decode-only latency **directly**
and must NOT be run through the correction script — that would subtract
prefill twice.

### 2. Post-hoc regression correction for already-collected data

`code/apply_latency_correction.py` recovers `elapsed = latency * n_gen_tokens`,
fits `elapsed = prefill + decode_rate * n_gen_tokens` per (source, model),
and rewrites `latency = (elapsed - prefill) / n_gen_tokens`.

Raw inputs are never modified. Corrected copies go to parallel directories,
each row keeping its original value in a `latency_raw` column and tagged
`latency_correction = regression_decode_only_v1`.

| Raw (untouched) | Corrected copy |
|---|---|
| `results/vessl_final/` | `results/vessl_final_latency_corrected/` |
| `results/mlx_calib_out/` | `results/mlx_calib_out_latency_corrected/` |

Raw data is also preserved in git history (initial import `c309ce1`, MLX
raw at `e0bdbc0`), including the two removed `_pipelinetest` duplicates.

## What the correction can and cannot rescue

**PyTorch/CUDA: correction works.** 0 of 1200 rows nulled. Usable.

**MLX: correction does NOT work.** The fitted prefill (1.0-1.7 s) exceeds the
*entire* elapsed time of many short responses, giving physically impossible
negative decode-only latencies. Those are set to NaN rather than fed into a
distance metric, but the loss is severe and **asymmetric by condition**:

| Model | Condition | Rows nulled |
|---|---|---|
| instruct | explicit_cot | 0/40 |
| instruct | explicit_no_cot | **24/40** |
| instruct | neutral_strict | 10/40 |
| thinking | explicit_cot | 0/40 |
| thinking | explicit_no_cot | **30/40** |
| thinking | neutral_strict | 0/40 |

Losing 60-75% of the `explicit_no_cot` pole — the pole that carries most of
the HCDS signal — makes corrected MLX HCDS numbers unusable. **The MLX run
must be regenerated with the fixed instrumentation.** No post-hoc method
recovers it.

That the correction fails this way is itself evidence of how large the
artifact is on MLX: for most no-CoT responses, prompt processing dominated
the entire measurement.

## Correction to an earlier claim in this work

An earlier ad-hoc version of this correction (run inline, before this script
existed) did **not** null the negative values — it let them through. Any MLX
"corrected" HCDS figures produced that way, including a reported StrategyQA
sign flip and a GSM8K near-tie, were computed with negative latencies inside
a Euclidean distance and should be discarded. They are not evidence of
anything. The PyTorch-side corrected figures from that same pass are
unaffected (no negatives occurred there) and stand.

## Merging rule

Rows generated **before** the instrumentation fix (estimated correction) and
**after** it (directly measured) must not be naively concatenated: within one
(model, dataset) group that would mix two different latency definitions
across conditions, reintroducing exactly the condition-aligned bias this
work removes. Correct the old rows first, then merge, and record in any
write-up that the halves differ in provenance — estimated vs. measured.

This applies directly to the in-flight mechanistic gap-fill run, whose new
rows are measured decode-only while their `explicit_cot` counterparts in
`results/vessl_final/` are not.

## Bottom line

- PyTorch/CUDA data: correctable, corrected, usable (with provenance noted).
- MLX data: not correctable; requires a rerun at n=50 on the paper's original
  8-bit checkpoints with the fixed instrumentation.
- Until that rerun exists, there is **no defensible cross-backend comparison**,
  and therefore no final answer on whether the paper's Instruct > Thinking
  asymmetry holds.
