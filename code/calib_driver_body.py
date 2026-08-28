import sys, json
sys.path.insert(0, "/content")
sys.modules.pop("hcds_calibration_pipeline", None)
sys.modules.pop("mech_gradient_pipeline", None)
import hcds_calibration_pipeline as hcp
import mech_gradient_pipeline as mgp

if "_HCDS_MODEL_CACHE" not in globals():
    _HCDS_MODEL_CACHE = {}

if MODE == "paraphrase":
    if "instruct" not in _HCDS_MODEL_CACHE:
        _HCDS_MODEL_CACHE["instruct"] = mgp.load_model_and_tokenizer("instruct")
    model, tokenizer = _HCDS_MODEL_CACHE["instruct"]
    with open(DATASET_FILE) as f:
        questions = json.load(f)
    qtexts = [q["question"] for q in questions]
    hcp.generate_paraphrases_file(model, tokenizer, qtexts, K_PARAPHRASES, 96, PARAPHRASE_FILE)
else:
    if MODEL_KEY not in _HCDS_MODEL_CACHE:
        _HCDS_MODEL_CACHE[MODEL_KEY] = mgp.load_model_and_tokenizer(MODEL_KEY)
    model, tokenizer = _HCDS_MODEL_CACHE[MODEL_KEY]
    with open(DATASET_FILE) as f:
        questions = json.load(f)
    with open(PARAPHRASE_FILE) as f:
        para_data = json.load(f)
    ex = questions[QI]
    paras = para_data[QI]["paraphrases"]
    assert para_data[QI]["question"] == ex["question"]
    import os
    os.makedirs(OUT_DIR, exist_ok=True)
    _conditions = globals().get("CONDITIONS_SUBSET", None)
    _out_suffix = globals().get("OUT_SUFFIX", "")
    hcp.process_question(
        model, tokenizer, QI, ex["question"], ex["answer"], paras,
        LAYER_IDX, SITE, MAX_NEW_TOKENS, MODEL_KEY, DATASET_KEY, OUT_DIR,
        conditions=_conditions, out_suffix=_out_suffix,
    )

print("DONE", flush=True)
