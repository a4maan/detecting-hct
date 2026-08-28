# HCDS — regenerate every artifact that runs without a GPU.
#
#   make verify     recompute the published numbers and compare  (~1 min)
#   make tables     emit the appendix table numbers
#   make sweeps     63-subset + Dirichlet sensitivity, Mahalanobis appendix
#   make effects    per-feature effect sizes and pole distributions
#   make audit      paraphrase quality audit
#   make multiplicity  Holm/BH correction across the reported test families
#   make figures    Figures 1, 2, 3, 5 and pipeline diagram
#   make all        everything above
#   make gpu-help   what the GPU-dependent stages need
#
# Figures are written to $(HCDS_FIGDIR); results are read from $(HCDS_RESULTS).
# Both default to the repository layout and can be overridden:
#
#   make figures HCDS_FIGDIR=/tmp/figs

PYTHON ?= python3
export HCDS_RESULTS
export HCDS_FIGDIR

.PHONY: all verify tables sweeps multiplicity effects audit figures gpu-help selftest clean

all: verify sweeps multiplicity effects audit tables figures
	@echo
	@echo "All laptop-reproducible artifacts regenerated."

verify:
	$(PYTHON) verify.py

selftest:
	$(PYTHON) hcds_utils.py

tables:
	$(PYTHON) make_tables.py

sweeps:
	$(PYTHON) length_residualised_hcds.py
	$(PYTHON) mahalanobis_hcds.py
	$(PYTHON) sensitivity_sweep.py

multiplicity:
	$(PYTHON) multiplicity.py

effects:
	$(PYTHON) per_feature_effects.py

audit:
	$(PYTHON) audit_paraphrases.py

figures:
	$(PYTHON) make_fig1.py
	$(PYTHON) make_fig2.py
	$(PYTHON) make_fig3_length_matched.py
	$(PYTHON) make_fig5_output_lengths.py
	$(PYTHON) make_pipeline_figure.py

gpu-help:
	@echo "Stages requiring a CUDA GPU and the model weights:"
	@echo "  python run_gsm8k_n500.py --model instruct --n 500"
	@echo "  python run_gemma_pilot.py --n 50"
	@echo "  python hcds_calibration_pipeline.py      # the main feature-extraction pipeline"
	@echo

clean:
	rm -f __pycache__/*.pyc
	@echo "Generated figures and results are left in place; remove them manually."
