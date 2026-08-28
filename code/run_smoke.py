import sys
sys.path.insert(0, "/content")
sys.modules.pop("mech_gradient_pipeline", None)
sys.argv = [
    "mech_gradient_pipeline.py",
    "--model", "instruct",
    "--n", "2",
    "--layer-stride", "12",
    "--sites", "residual",
    "--max-new-tokens", "64",
    "--baseline-max-new-tokens", "512",
    "--out-dir", "/content/out_smoke",
]
import mech_gradient_pipeline
mech_gradient_pipeline.main()
