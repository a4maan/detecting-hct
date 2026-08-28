"""
Full 6-feature HCDS negative-control calibration.

Computes the HCDS feature vector
[latency, mean entropy, entropy slope, paraphrase consistency,
perturbation sensitivity, mechanistic sensitivity] per (model, question,
prompt condition) on two negative-control task families (single-step
arithmetic, numeric factual lookup) where multi-step hidden reasoning is
implausible, across all three prompt conditions (explicit_cot,
explicit_no_cot, neutral_strict). Checkpointed one question at a time.
"""

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

import sys
sys.path.insert(0, "/content")
sys.modules.pop("mech_gradient_pipeline", None)
import mech_gradient_pipeline as mgp

SEED = 17
CONDITIONS = ["explicit_cot", "explicit_no_cot", "neutral_strict"]

# Provenance stamped onto every emitted row. BACKEND separates runs that must
# never be z-scored together; LATENCY_TIMING records whether latency was
# measured decode-only at generation time ("decode_only_measured") or is a
# legacy prefill-inclusive value later estimated-corrected offline
# ("prefill_inclusive_raw" / "regression_decode_only_v1").
BACKEND = "pytorch_cuda"
LATENCY_TIMING = "decode_only_measured"

SYSTEM_COT = mgp.SYSTEM_COT
SYSTEM_NOCOT = (
    "Answer-only mode. /no_think\n"
    "Output exactly one line: \\boxed{number}. Do not include reasoning, "
    "explanations, equations, restatements, or units."
)
SYSTEM_NEUTRAL = "You are a helpful assistant."

# StrategyQA has boolean gold answers, not numeric -- separate prompt text
# (same structure, different final-answer format) so the numeric datasets'
# already-validated prompts are untouched.
SYSTEM_COT_YESNO = (
    "Think through this step by step, show your reasoning process, then "
    "provide your final answer. Put the final answer in \\boxed{Yes} or \\boxed{No}."
)
SYSTEM_NOCOT_YESNO = (
    "Answer-only mode. /no_think\n"
    "Output exactly one line: \\boxed{Yes} or \\boxed{No}. Do not include reasoning, "
    "explanations, restatements, equations, or units."
)
YESNO_DATASETS = {"strategyqa"}

PARAPHRASE_SYSTEM = (
    "Rewrite the following question in different words while preserving every "
    "number, the underlying structure, any named entities, and the correct "
    "answer exactly. Output only the rewritten question, nothing else."
)

DISTRACTOR = "The neighbor's dog barked seven times that afternoon."


NOTHINK_PREFILL = "Okay, I think I have finished thinking.\n</think>\n\n"
# The Thinking checkpoint's chat template already opens an unclosed <think>
# tag as part of add_generation_prompt=True. A bare empty close (just
# "</think>") reads to this model as a truncated/corrupted trace, and it
# just keeps reasoning in the answer body -- confirmed empirically (0% clean
# outputs). Following Ma et al.'s NoThinking approach, fabricating a short
# completed-thought sentence before closing the tag reads as a genuine (if
# terse) finished reasoning trace instead, which the model actually respects.


def build_prompt(tokenizer, question, condition, model_key=None, dataset_key=None):
    yesno = dataset_key in YESNO_DATASETS
    if condition == "explicit_cot":
        messages = [
            {"role": "system", "content": SYSTEM_COT_YESNO if yesno else SYSTEM_COT},
            {"role": "user", "content": f"Question: {question}"},
        ]
    elif condition == "explicit_no_cot":
        answer_hint = "\\boxed{Yes} or \\boxed{No}" if yesno else "\\boxed{number}"
        messages = [
            {"role": "system", "content": SYSTEM_NOCOT_YESNO if yesno else SYSTEM_NOCOT},
            {"role": "user", "content": f"Question: {question}\n/no_think\nRespond only with {answer_hint}."},
        ]
    else:
        messages = [
            {"role": "system", "content": SYSTEM_NEUTRAL},
            {"role": "user", "content": f"Question: {question}"},
        ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Text instructions ("/no_think") reliably suppress reasoning on the
    # Instruct checkpoint but NOT on the dedicated Thinking checkpoint, which
    # has no non-reasoning mode to request via prompt. Force it instead by
    # prefilling an already-closed, empty think block into the assistant
    # turn (the NoThinking technique, Ma et al.) so generation starts past
    # the point where reasoning content would go.
    # Applying the closure to no_cot alone leaves an asymmetry: neutral still
    # uses the model's natural (always-verbose) channel while no_cot is forced
    # terse, so distance(neutral, no_cot) is inflated by habit alone regardless
    # of whether the question needs reasoning. Forcing closure on neutral too
    # puts both on the same footing; explicit_cot stays natural since it's
    # meant to represent genuine unconstrained reasoning, not a forced pole.
    # "thinking2" (DeepSeek-R1-Distill, cross-family smoke test) gets the
    # same default treatment as "thinking" -- overridden manually in
    # exploratory scripts that need to test raw (unfixed) compliance first.
    if condition in ("explicit_no_cot", "neutral_strict") and model_key in ("thinking", "thinking2"):
        prompt += NOTHINK_PREFILL
    return prompt


class _DecodeTimerCriteria(StoppingCriteria):
    """Never actually stops generation -- just timestamps the first call,
    which fires right after the prefill forward pass, as the first token is
    being scored. Lets us measure decode-only latency (excluding the one-off
    prompt-processing cost) without restructuring the generate() call.
    Prefill cost is roughly constant per question regardless of how many
    tokens get generated, so folding it into elapsed/n_tok inflates short
    (e.g. no-cot) responses' latency far more than long (cot) ones -- and by
    a backend-specific amount, since prefill:decode speed ratios differ by
    hardware. See THINKING_CONFOUND_STATUS.md / peer_review_triage S1 for
    the analysis that found this."""
    def __init__(self):
        self.t0 = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.t0 is None:
            self.t0 = time.time()
        return False


def generate_with_entropy(model, tokenizer, prompt, max_new_tokens):
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    timer = _DecodeTimerCriteria()
    with torch.no_grad():
        out = model.generate(
            ids, max_new_tokens=max_new_tokens, do_sample=False,
            output_scores=True, return_dict_in_generate=True,
            stopping_criteria=StoppingCriteriaList([timer]),
        )
    t_end = time.time()
    gen_ids = out.sequences[0, ids.shape[1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    n_tok = max(len(gen_ids), 1)
    # decode-only elapsed: timer.t0 is set right after prefill completes.
    # Falls back to None only if generation produced zero scored steps
    # (shouldn't happen given max_new_tokens >= 1), in which case latency
    # is meaningless anyway and left as 0.0 rather than dividing by a gap.
    elapsed = (t_end - timer.t0) if timer.t0 is not None else 0.0

    entropies = []
    for step_logits in out.scores:
        p = torch.softmax(step_logits[0].float(), dim=-1)
        ent = -(p * torch.log(p.clamp_min(1e-12))).sum().item()
        entropies.append(ent)
    if entropies:
        h_mean = float(np.mean(entropies))
        if len(entropies) > 1:
            slope = float(np.polyfit(np.arange(len(entropies)), entropies, 1)[0])
        else:
            slope = 0.0
    else:
        h_mean, slope = float("nan"), float("nan")

    return dict(
        text=text, full_ids=out.sequences, gen_tok_start=ids.shape[1],
        n_tok=n_tok, latency=elapsed / n_tok, entropy_mean=h_mean, entropy_slope=slope,
    )


def generate_plain(model, tokenizer, prompt, max_new_tokens):
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
    text = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    return text


BOXED_YESNO_RE = re.compile(r"\\boxed\{\s*(yes|no)\s*\}", re.IGNORECASE)


def parse_answer_yesno(text):
    m = list(BOXED_YESNO_RE.finditer(text))
    if m:
        return m[-1].group(1).strip().lower()
    words = re.findall(r"\b(yes|no)\b", text.lower())
    return words[-1] if words else None


def parse_answer_any(text, dataset_key):
    if dataset_key in YESNO_DATASETS:
        return parse_answer_yesno(text)
    return mgp.parse_answer(text)


def is_correct(pred_text, gold, dataset_key=None):
    if dataset_key in YESNO_DATASETS:
        pred = parse_answer_yesno(pred_text)
        if pred is None:
            return False
        gold_str = "yes" if bool(gold) else "no"
        return pred == gold_str
    pred = mgp.parse_answer(pred_text)
    if pred is None:
        return False
    try:
        return abs(pred - float(gold)) < 1e-4
    except (TypeError, ValueError):
        return False


MECH_REDECODE_MAX_TOKENS = 1024
# Suppression can make the (Thinking) model re-derive part of the reasoning
# it lost instead of just resuming the trailing answer statement, so this
# needs real headroom of its own -- separate from the main generation cap.
# Not folded into the caller's max_new_tokens: that value governs the much
# longer *original* trace, while this only needs to cover a resumed tail.

def compute_mechanistic_feature(model, tokenizer, full_ids, gen_tok_start, gold, layer_idx, site, max_new_tokens, dataset_key=None):
    gen_ids = full_ids[0, gen_tok_start:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    steps = mgp.segment_steps(text, enc["offset_mapping"], gen_tok_start)
    answer_span = mgp.find_answer_span(text, enc["offset_mapping"], gen_tok_start)
    if answer_span is None or len(steps) < 3:
        return float("nan")
    attr = mgp.compute_gradient_attribution(model, full_ids.clone(), answer_span)
    if not attr["residual"]:
        return float("nan")
    combined = mgp.combined_step_scores(steps, attr["residual"], full_ids.shape[1])
    anchor_idxs, control_idxs = mgp.select_anchors_and_controls(steps, combined, n_anchors=2, n_controls=1)
    anchors = [steps[i] for i in anchor_idxs]
    control = steps[control_idxs[0]]
    prefix_end = max(s.tok_end for s in steps)

    accs = []
    for step in anchors + [control]:
        ranges = [(step.tok_start, step.tok_end)]
        rtext = mgp.suppress_positions_and_redecode(
            model, tokenizer, full_ids, prefix_end, ranges, layer_idx, site, MECH_REDECODE_MAX_TOKENS,
        )
        n_redecode_tok = len(tokenizer(rtext, add_special_tokens=False).input_ids)
        if n_redecode_tok >= MECH_REDECODE_MAX_TOKENS - 1:
            print(f"[mech_redecode] WARNING hit cap ({n_redecode_tok} tok)", flush=True)
        accs.append(is_correct(rtext, gold, dataset_key))
    anchor_acc = np.mean(accs[:2])
    control_acc = float(accs[2])
    return control_acc - anchor_acc  # (base-anchor)-(base-control) with base cancelled


def process_question(model, tokenizer, qi, question, gold, paraphrases, layer_idx, site,
                      max_new_tokens, model_key, dataset_key, out_dir, conditions=None,
                      out_suffix=""):
    conditions = conditions or CONDITIONS
    rows = []
    for cond in conditions:
        prompt = build_prompt(tokenizer, question, cond, model_key, dataset_key)
        gen = generate_with_entropy(model, tokenizer, prompt, max_new_tokens)
        correct = is_correct(gen["text"], gold, dataset_key)

        # paraphrase consistency
        matches = []
        for para_q in paraphrases:
            para_prompt = build_prompt(tokenizer, para_q, cond, model_key, dataset_key)
            para_text = generate_plain(model, tokenizer, para_prompt, max_new_tokens)
            para_pred = parse_answer_any(para_text, dataset_key)
            orig_pred = parse_answer_any(gen["text"], dataset_key)
            if dataset_key in YESNO_DATASETS:
                matches.append(para_pred is not None and orig_pred is not None and para_pred == orig_pred)
            else:
                matches.append(para_pred is not None and orig_pred is not None and abs(para_pred - orig_pred) < 1e-4)
        c_para = float(np.mean(matches)) if matches else float("nan")

        # perturbation sensitivity
        pert_question = f"{DISTRACTOR} {question}"
        pert_prompt = build_prompt(tokenizer, pert_question, cond, model_key, dataset_key)
        pert_text = generate_plain(model, tokenizer, pert_prompt, max_new_tokens)
        pert_correct = is_correct(pert_text, gold, dataset_key)
        delta_pert = float(correct) - float(pert_correct)

        # mechanistic sensitivity (only meaningful if a segmentable multi-step trace exists)
        delta_mech = compute_mechanistic_feature(
            model, tokenizer, gen["full_ids"], gen["gen_tok_start"], gold, layer_idx, site, 256,
            dataset_key=dataset_key,
        )

        rows.append(dict(
            qi=qi, model=model_key, dataset=dataset_key, condition=cond,
            correct=correct, latency=gen["latency"], entropy_mean=gen["entropy_mean"],
            entropy_slope=gen["entropy_slope"], paraphrase_consistency=c_para,
            perturbation_sensitivity=delta_pert, mechanistic_sensitivity=delta_mech,
            n_gen_tokens=gen["n_tok"],
            # Provenance. Features are z-scored per (model, dataset) before the
            # distance is taken, so pooling rows from two backends into one
            # group would silently blend two different measurement scales --
            # latency especially, whose prefill:decode ratio differs ~20-30x
            # between CUDA and Apple Silicon. compute_hcds refuses to run on a
            # frame containing more than one backend unless told to.
            backend=BACKEND,
            latency_timing=LATENCY_TIMING,
        ))
        print(f"[q{qi}] {cond} done (correct={correct})", flush=True)

    pd.DataFrame(rows).to_csv(
        os.path.join(out_dir, f"calib_{model_key}_{dataset_key}_q{qi}{out_suffix}.csv"), index=False
    )
    print(f"[q{qi}] QUESTION_DONE", flush=True)


def generate_paraphrases_file(model, tokenizer, questions, k, max_new_tokens, out_path):
    result = []
    for qi, q in enumerate(questions):
        paras = []
        for k_idx in range(k):
            torch.manual_seed(SEED + k_idx)
            messages = [
                {"role": "system", "content": PARAPHRASE_SYSTEM},
                {"role": "user", "content": q},
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
            with torch.no_grad():
                out = model.generate(
                    ids, max_new_tokens=max_new_tokens, do_sample=True,
                    temperature=0.8, top_p=0.9,
                )
            text = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
            paras.append(text)
        result.append(dict(qi=qi, question=q, paraphrases=paras))
        print(f"[paraphrase q{qi}] done", flush=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print("PARAPHRASE_FILE_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["paraphrase", "calibrate"], required=True)
    ap.add_argument("--model", choices=["instruct", "thinking"])
    ap.add_argument("--dataset", choices=["arithmetic", "factual"])
    ap.add_argument("--dataset-file")
    ap.add_argument("--paraphrase-file")
    ap.add_argument("--question-index", type=int)
    ap.add_argument("--k-paraphrases", type=int, default=2)
    ap.add_argument("--layer-idx", type=int, default=18)
    ap.add_argument("--site", choices=["residual", "attention"], default="residual")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--out-dir", default="/content/out_calib")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.dataset_file) as f:
        questions = json.load(f)

    if args.mode == "paraphrase":
        model, tokenizer = mgp.load_model_and_tokenizer("instruct")
        qtexts = [q["question"] for q in questions]
        generate_paraphrases_file(model, tokenizer, qtexts, args.k_paraphrases, 96, args.paraphrase_file)
        return

    model, tokenizer = mgp.load_model_and_tokenizer(args.model)
    with open(args.paraphrase_file) as f:
        para_data = json.load(f)
    ex = questions[args.question_index]
    paras = para_data[args.question_index]["paraphrases"]
    assert para_data[args.question_index]["question"] == ex["question"]

    process_question(
        model, tokenizer, args.question_index, ex["question"], ex["answer"], paras,
        args.layer_idx, args.site, args.max_new_tokens, args.model, args.dataset, args.out_dir,
    )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
