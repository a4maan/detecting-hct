#!/usr/bin/env bash
#
# Regenerate every HCDS artifact that runs without a GPU, in order.
# Equivalent to `make all`, for anyone who would rather not use make.
#
#   ./run_all.sh                      # into the default figure directory
#   HCDS_FIGDIR=/tmp/figs ./run_all.sh
#
# Reads results from $HCDS_RESULTS (default: ../results) and writes figures to
# $HCDS_FIGDIR. Takes a couple of minutes on a laptop; no model weights needed.

set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"

step() { printf '\n\033[1m== %s\033[0m\n' "$1"; }

step "Self-checks (identities that must hold before anything else)"
"$PYTHON" hcds_utils.py

step "Verify published numbers against the included data"
"$PYTHON" verify.py

step "Per-feature effect sizes and pole distributions"
"$PYTHON" per_feature_effects.py

step "Paraphrase quality audit"
"$PYTHON" audit_paraphrases.py

step "Length-adjusted HCDS (headline + negative controls)"
"$PYTHON" length_residualised_hcds.py

step "Correlation-aware (Mahalanobis) appendix"
"$PYTHON" mahalanobis_hcds.py

step "Sensitivity: 63 feature subsets + 10,000-draw Dirichlet"
"$PYTHON" sensitivity_sweep.py

step "Appendix tables"
"$PYTHON" make_tables.py

step "Figures 1, 2, 3, 5 and pipeline diagram"
"$PYTHON" make_fig1.py
"$PYTHON" make_fig2.py
"$PYTHON" make_fig3_length_matched.py
"$PYTHON" make_fig5_output_lengths.py
"$PYTHON" make_pipeline_figure.py

step "Done"
cat <<'EOF'
All laptop-reproducible artifacts regenerated.

Stages that need a CUDA GPU and the model weights:
  python run_gsm8k_n500.py --model instruct --n 500
  python run_gemma_pilot.py --n 50
EOF
