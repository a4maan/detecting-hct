import sys
sys.path.insert(0, "/content")
sys.modules.pop("mech_gradient_pipeline", None)
import mech_gradient_pipeline as mgp

if "_MGP_CACHE" not in globals():
    _MGP_CACHE = {}
if MODEL_KEY not in _MGP_CACHE:
    _MGP_CACHE[MODEL_KEY] = mgp.load_model_and_tokenizer(MODEL_KEY)
model, tokenizer = _MGP_CACHE[MODEL_KEY]

questions = mgp.load_gsm8k(N_TOTAL, mgp.SEED)
ex = questions[QI]
question, gold = ex["question"], mgp.parse_gold(ex["answer"])

if MODE == "sweep":
    layer_ids = mgp.layer_sweep_ids(model, LAYER_STRIDE)
    mgp.process_question_sweep(
        model, tokenizer, QI, question, gold, layer_ids, SITES,
        MAX_NEW_TOKENS, BASELINE_MAX_NEW_TOKENS, MODEL_KEY, OUT_DIR,
    )
else:
    mgp.process_question_joint(
        model, tokenizer, QI, question, gold, JOINT_SITE, JOINT_LAYER,
        MAX_NEW_TOKENS, BASELINE_MAX_NEW_TOKENS, MODEL_KEY, OUT_DIR,
    )

print("DONE", flush=True)
