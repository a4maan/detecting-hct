# HCDS — Detecting Hidden Chain-of-Thought in Large Language Models

Complete research artifact for *Detecting Hidden Chain-of-Thought in Large Language
Models With Linguistic, Behavioral, and Mechanistic Indicators*. This repository contains
the evaluation code, question sets, per-question result files, run logs, verification
scripts, and figure generators used for the workshop submissions.

HCDS asks whether a model's neutral-prompt behavior is closer to its explicit-CoT behavior
or its explicit-no-CoT behavior across six features:

```text
latency, entropy_mean, entropy_slope, paraphrase_consistency,
perturbation_sensitivity, mechanistic_sensitivity
```

For question `q`, `HCDS_q = D(neutral, no_cot) - D(neutral, cot)`. The primary
analysis residualises each feature on `log(n_gen_tokens)`, then z-scores within each
backend/model/dataset group.

## Quick Start

The included per-question CSVs reproduce the reported numerical results without model
weights or a GPU:

```bash
cd code
python3 -m pip install -r requirements.txt
python3 verify.py
```

Expected final line:

```text
60/60 values match the published paper.
```

To regenerate every CPU-reproducible analysis and figure:

```bash
cd code
make all
```

Generated figures are written to `artifacts/figures/`. Override the default paths with
`HCDS_RESULTS` and `HCDS_FIGDIR` if needed.

## Repository Layout

```text
artifacts/figures/  Published figure assets and regenerated figures
code/               Evaluation, analysis, verification, and figure scripts
data/               Evaluation questions and generated paraphrase sets
docs/               Methodology and latency-correction notes
logs/               Raw logs from long-running CUDA jobs
mlx_backend_check/  Standalone Apple Silicon backend verification
results/            Raw, corrected, merged, and canonical per-question outputs
```

## Reproduction Commands

All commands below run from `code/`.

| Command | Output |
| --- | --- |
| `python3 verify.py` | Recomputes and checks 60 reported values |
| `python3 hcds_utils.py` | Checks per-question HCDS arithmetic |
| `python3 length_residualised_hcds.py` | Primary and control HCDS tables |
| `python3 mahalanobis_hcds.py` | Correlation-aware HCDS analysis |
| `python3 sensitivity_sweep.py` | Feature-subset and weight sweeps |
| `python3 multiplicity.py` | Holm and Benjamini-Hochberg corrections |
| `python3 per_feature_effects.py` | Per-feature effects and pole distributions |
| `python3 audit_paraphrases.py` | Paraphrase quality audit |
| `python3 make_tables.py` | Appendix table values |
| `python3 make_fig1.py` | Cross-dataset HCDS figure |
| `python3 make_fig2.py` | Robustness and ablation figure |
| `python3 make_fig3_length_matched.py` | Length-matched analysis figure |
| `python3 make_fig5_output_lengths.py` | Output-length figure |
| `python3 make_pipeline_figure.py` | Methodology pipeline diagram |

## Canonical Results

- `results/merged_final/` contains the canonical PyTorch/CUDA bf16 arm: eight merged
  CSVs, 1,200 rows, `n=50` per model/dataset/prompt cell, with corrected decode-only
  latency and mechanistic gap filling.
- `results/mlx_final_n50/` contains the canonical Apple Silicon MLX 8-bit arm: 400 CSVs,
  1,200 rows, with measured decode-only latency.
- `results/natural_neutral/` contains 200 rows comparing natural and force-closed neutral
  prompting.
- Earlier and intermediate runs remain under `results/` for provenance. The verification
  and analysis scripts default only to the canonical directories.

## Full Inference

Regenerating raw model outputs requires the corresponding hardware and model weights:

```bash
python3 hcds_calibration_pipeline.py --model instruct --dataset gsm8k
python3 hcds_calibration_pipeline.py --model thinking --dataset gsm8k
python3 mech_gradient_pipeline.py --model instruct --sites residual attention
python3 run_gsm8k_n500.py --model instruct --n 500
python3 run_gemma_pilot.py --n 50
```

The CUDA pipeline targets a GPU with at least 24 GB VRAM. The MLX scripts require Apple
Silicon with `mlx` and `mlx-lm`. Batch scripts named `orchestrate*.sh` and `vessl_*.py`
record the original long-run orchestration.

## Environment

The CPU analysis environment is pinned in `code/requirements.txt` and was verified with
Python 3, NumPy 2.5.1, pandas 3.0.5, SciPy 1.18.0, Matplotlib 3.11.1, and scikit-learn
1.9.0. GPU packages are listed as optional comments because the exact original inference
versions were not recorded.

## Provenance Notes

- Backends are never pooled. `compute_hcds.check_provenance()` rejects mixed CUDA and
  MLX inputs because their latency scales are not interchangeable.
- The primary score uses length residualisation. Unadjusted values remain supplementary
  diagnostics.
- `mechanistic_sensitivity` is sparse by construction and is dimension-rescaled only over
  features available for each pairwise comparison.
- `mech_gradient_pipeline.py` is the surviving gradient-attribution implementation used
  for reproducible inference. Published static figure assets are retained in
  `artifacts/figures/`.

No credentials, private keys, identity-bearing local paths, manuscript review files, or
author identity metadata are included in this folder.
