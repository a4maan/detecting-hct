import sys
sys.path.insert(0, "/content")
sys.modules.pop("mech_gradient_pipeline", None)
sys.argv = [
    "mech_gradient_pipeline.py",
    "--model", "thinking",
    "--n", "10",
    "--layer-stride", "4",
    "--sites", "residual", "attention",
    "--max-new-tokens", "256",
    "--baseline-max-new-tokens", "1024",
    "--out-dir", "/content/out_full",
]
import mech_gradient_pipeline
mech_gradient_pipeline.main()
