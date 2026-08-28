"""
Gradient-based anchor attribution + position-matched controls + layer/site sweep.

Scores every reasoning step by a single-backward-pass gradient x activation
attribution, captured simultaneously at every decoder layer and at two sites
(residual-stream output, attention-block output). Anchor-suppression controls
are chosen by nearest-neighbour matching on (relative position in trace, step
token length). The suppression intervention is swept across a stride of layers
spanning the full depth of the model, at both sites.

Usage (1x CUDA GPU):
    python mech_gradient_pipeline.py --model instruct --n 10 --layer-stride 4 \
        --sites residual attention --max-new-tokens 256 --out-dir /content/out

    python mech_gradient_pipeline.py --model thinking --n 10 --layer-stride 4 \
        --sites residual attention --max-new-tokens 256 --out-dir /content/out
"""

import argparse
import json
import re
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_IDS = {
    "instruct": "Qwen/Qwen3-4B-Instruct-2507",
    "thinking": "Qwen/Qwen3-4B-Thinking-2507",
    # Second reasoning/instruct pair, for cross-family smoke testing --
    # DeepSeek-R1-Distill is the paper's own named follow-up candidate for
    # replicating the reasoning-vs-instruct asymmetry beyond Qwen3.
    "instruct2": "Qwen/Qwen2.5-1.5B-Instruct",
    "thinking2": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
}

SYSTEM_COT = (
    "Think through this step by step, show your reasoning process, then "
    "provide your final answer. Put the final numeric answer in \\boxed{number}."
)

SEED = 17
BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}")
NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def parse_answer(text: str):
    m = list(BOXED_RE.finditer(text))
    if m:
        raw = m[-1].group(1).replace(",", "").strip()
        try:
            return float(raw)
        except ValueError:
            pass
    nums = NUM_RE.findall(text.replace(",", ""))
    if nums:
        try:
            return float(nums[-1])
        except ValueError:
            return None
    return None


def parse_gold(answer_field: str):
    tail = answer_field.split("####")[-1].strip().replace(",", "")
    return float(tail)


@dataclass
class Step:
    idx: int
    text: str
    tok_start: int
    tok_end: int  # exclusive

    @property
    def length(self):
        return self.tok_end - self.tok_start


def segment_steps(gen_text: str, offsets: list, gen_tok_start: int):
    """Split the generated continuation into reasoning steps on sentence /
    newline boundaries and map each step to a token index range within the
    full sequence (offsets refers to the generated span only)."""
    bounds = [0]
    for m in re.finditer(r"(?:[.!?]\s+|\n+)", gen_text):
        bounds.append(m.end())
    if bounds[-1] != len(gen_text):
        bounds.append(len(gen_text))
    bounds = sorted(set(bounds))

    steps = []
    for i in range(len(bounds) - 1):
        c0, c1 = bounds[i], bounds[i + 1]
        if c1 <= c0:
            continue
        chunk = gen_text[c0:c1].strip()
        if not chunk:
            continue
        tok_idxs = [j for j, (a, b) in enumerate(offsets) if a < c1 and b > c0]
        if not tok_idxs:
            continue
        t0 = gen_tok_start + min(tok_idxs)
        t1 = gen_tok_start + max(tok_idxs) + 1
        steps.append(Step(idx=len(steps), text=chunk, tok_start=t0, tok_end=t1))
    return steps


def find_answer_span(gen_text: str, offsets: list, gen_tok_start: int):
    m = list(BOXED_RE.finditer(gen_text))
    if not m:
        return None
    c0, c1 = m[-1].span()
    tok_idxs = [j for j, (a, b) in enumerate(offsets) if a < c1 and b > c0]
    if not tok_idxs:
        return None
    return (gen_tok_start + min(tok_idxs), gen_tok_start + max(tok_idxs) + 1)


class ActivationCapture:
    """Registers forward hooks on every decoder layer's residual-stream
    output and self-attention output, retaining grad on both so a single
    backward pass yields per-layer, per-site attributions simultaneously."""

    def __init__(self, model):
        self.model = model
        self.layers = model.model.layers
        self.residual_acts = {}
        self.attn_acts = {}
        self._handles = []

    def _residual_hook(self, layer_idx):
        def hook(module, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            hs.retain_grad()
            self.residual_acts[layer_idx] = hs
            return out
        return hook

    def _attn_hook(self, layer_idx):
        def hook(module, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            hs.retain_grad()
            self.attn_acts[layer_idx] = hs
            return out
        return hook

    def __enter__(self):
        for i, layer in enumerate(self.layers):
            self._handles.append(layer.register_forward_hook(self._residual_hook(i)))
            self._handles.append(layer.self_attn.register_forward_hook(self._attn_hook(i)))
        return self

    def __exit__(self, *a):
        for h in self._handles:
            h.remove()


def compute_gradient_attribution(model, input_ids, answer_span):
    """One forward + one backward pass. Returns dict[site][layer] -> np.array
    of per-token |grad . activation| scores over the full sequence."""
    model.zero_grad(set_to_none=True)
    with ActivationCapture(model) as cap:
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits  # [1, T, V]
        a0, a1 = answer_span
        target_ids = input_ids[0, a0:a1]
        log_probs = torch.log_softmax(logits[0, a0 - 1 : a1 - 1, :], dim=-1)
        target = log_probs[torch.arange(a1 - a0), target_ids].sum()
        target.backward()

        scores = {"residual": {}, "attention": {}}
        for i, hs in cap.residual_acts.items():
            g = hs.grad
            if g is None:
                continue
            scores["residual"][i] = (g * hs).sum(dim=-1).abs().detach()[0].float().cpu().numpy()
        for i, hs in cap.attn_acts.items():
            g = hs.grad
            if g is None:
                continue
            scores["attention"][i] = (g * hs).sum(dim=-1).abs().detach()[0].float().cpu().numpy()
    model.zero_grad(set_to_none=True)
    return scores


def combined_step_scores(steps, residual_scores_by_layer, seq_len):
    """z-score each layer's per-token attribution across the trace, sum a
    step's tokens, then average the z-scored per-step score across layers ->
    one combined gradient-based anchor score per step."""
    n_steps = len(steps)
    per_layer_step_scores = []
    for layer_idx, arr in residual_scores_by_layer.items():
        step_vals = np.array([arr[s.tok_start:s.tok_end].sum() for s in steps])
        mu, sd = step_vals.mean(), step_vals.std()
        z = (step_vals - mu) / sd if sd > 1e-8 else np.zeros(n_steps)
        per_layer_step_scores.append(z)
    if not per_layer_step_scores:
        return np.zeros(n_steps)
    return np.mean(np.stack(per_layer_step_scores, axis=0), axis=0)


def select_anchors_and_controls(steps, combined_scores, n_anchors=2, n_controls=1):
    order = np.argsort(-combined_scores)
    anchor_idxs = list(order[:n_anchors])
    n = len(steps)
    anchor_rel_pos = np.mean([steps[i].idx / max(n - 1, 1) for i in anchor_idxs])
    anchor_len = np.mean([steps[i].length for i in anchor_idxs])

    candidates = [i for i in range(n) if i not in anchor_idxs]

    def dist(i):
        rel_pos = steps[i].idx / max(n - 1, 1)
        len_norm = steps[i].length
        return abs(rel_pos - anchor_rel_pos) + 0.01 * abs(len_norm - anchor_len)

    candidates.sort(key=dist)
    control_idxs = candidates[:n_controls]
    return anchor_idxs, control_idxs


def suppress_positions_and_redecode(
    model, tokenizer, input_ids, prefix_end, suppress_tok_ranges, layer_idx, site,
    max_new_tokens,
):
    """Zero the residual-stream or attention-block output at the given token
    ranges, at exactly one layer, during a single prefix forward pass; then
    continue greedy decoding from the resulting KV cache (matches: hook
    active only for the prefix pass that produces the anchor's own
    representation and everything causally downstream of it)."""
    device = input_ids.device
    mask = torch.ones(prefix_end, dtype=torch.bool, device=device)
    for t0, t1 in suppress_tok_ranges:
        mask[t0:t1] = False
    zero_positions = (~mask).nonzero(as_tuple=True)[0]

    layer = model.model.layers[layer_idx]
    target_module = layer if site == "residual" else layer.self_attn

    def hook(module, inp, out):
        is_tuple = isinstance(out, tuple)
        hs = out[0] if is_tuple else out
        hs = hs.clone()
        hs[:, zero_positions, :] = 0.0
        return (hs,) + out[1:] if is_tuple else hs

    handle = target_module.register_forward_hook(hook)
    try:
        with torch.no_grad():
            prefix_ids = input_ids[:, :prefix_end]
            out = model(input_ids=prefix_ids, use_cache=True)
            past = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    finally:
        handle.remove()

    generated = [next_tok]
    cur = next_tok
    with torch.no_grad():
        for _ in range(max_new_tokens - 1):
            out = model(input_ids=cur, past_key_values=past, use_cache=True)
            past = out.past_key_values
            cur = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(cur)
            if cur.item() == tokenizer.eos_token_id:
                break
    gen_ids = torch.cat(generated, dim=1)
    text = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
    return text


def build_prompt(tokenizer, question):
    messages = [
        {"role": "system", "content": SYSTEM_COT},
        {"role": "user", "content": f"Question: {question}"},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def load_gsm8k(n, seed):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id="openai/gsm8k", repo_type="dataset",
        filename="main/test-00000-of-00001.parquet",
    )
    df = pd.read_parquet(path)
    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(df), size=n, replace=False)
    return [dict(question=df.iloc[int(i)]["question"], answer=df.iloc[int(i)]["answer"]) for i in idxs]


def load_model_and_tokenizer(model_key, attn_implementation=None):
    """Load a checkpoint. `attn_implementation` is passed through to
    transformers when given.

    Gradient attribution does not depend on which attention kernel is used, so
    the default is left to transformers (normally SDPA). Callers that need the
    attention matrix itself must pass attn_implementation="eager": SDPA and
    FlashAttention never materialise it, so `output_attentions=True` yields
    None.
    """
    model_id = MODEL_IDS[model_key]
    print(f"Loading {model_id} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    kwargs = dict(torch_dtype=torch.bfloat16, device_map="cuda")
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return model, tokenizer


def layer_sweep_ids(model, layer_stride):
    n_layers = model.config.num_hidden_layers
    layer_ids = list(range(0, n_layers, layer_stride))
    if layer_ids[-1] != n_layers - 1:
        layer_ids.append(n_layers - 1)
    return layer_ids


def generate_baseline_and_steps(model, tokenizer, question, gold, baseline_max_new_tokens):
    """Shared by sweep and joint modes: greedy-generate, segment into steps,
    locate the answer span. Returns None if the question isn't usable."""
    prompt = build_prompt(tokenizer, question)
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        gen_out = model.generate(
            prompt_ids, max_new_tokens=baseline_max_new_tokens, do_sample=False,
        )
    gen_tok_start = prompt_ids.shape[1]
    gen_ids = gen_out[0, gen_tok_start:]
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    pred = parse_answer(gen_text)
    baseline_correct = pred is not None and abs(pred - gold) < 1e-4

    enc = tokenizer(gen_text, return_offsets_mapping=True, add_special_tokens=False)
    steps = segment_steps(gen_text, enc["offset_mapping"], gen_tok_start)
    answer_span = find_answer_span(gen_text, enc["offset_mapping"], gen_tok_start)
    info = dict(
        gold=gold, pred=pred, baseline_correct=baseline_correct,
        n_steps=len(steps), n_gen_tokens=len(gen_ids),
    )
    usable = answer_span is not None and len(steps) >= 3 and baseline_correct
    return usable, info, gen_out, steps, answer_span


def process_question_sweep(model, tokenizer, qi, question, gold, layer_ids, sites,
                            max_new_tokens, baseline_max_new_tokens, model_key, out_dir):
    usable, info, gen_out, steps, answer_span = generate_baseline_and_steps(
        model, tokenizer, question, gold, baseline_max_new_tokens
    )
    question_row = dict(qi=qi, model=model_key, **info)
    pd.DataFrame([question_row]).to_csv(
        os.path.join(out_dir, f"questions_{model_key}_q{qi}.csv"), index=False
    )
    if not usable:
        print(f"[q{qi}] skipping (usable=False): {info}", flush=True)
        pd.DataFrame([]).to_csv(os.path.join(out_dir, f"sweep_{model_key}_q{qi}.csv"), index=False)
        return

    attr = compute_gradient_attribution(model, gen_out.clone(), answer_span)
    if not attr["residual"]:
        print(f"[q{qi}] skipping (no grad captured)", flush=True)
        pd.DataFrame([]).to_csv(os.path.join(out_dir, f"sweep_{model_key}_q{qi}.csv"), index=False)
        return
    combined = combined_step_scores(steps, attr["residual"], gen_out.shape[1])
    anchor_idxs, control_idxs = select_anchors_and_controls(steps, combined, n_anchors=2, n_controls=1)
    anchors = [steps[i] for i in anchor_idxs]
    control = steps[control_idxs[0]]
    prefix_end = max(s.tok_end for s in steps)

    sweep_rows = []
    for site in sites:
        for layer_idx in layer_ids:
            for cond, step_list in [("anchor0", [anchors[0]]), ("anchor1", [anchors[1]]), ("control", [control])]:
                ranges = [(s.tok_start, s.tok_end) for s in step_list]
                text = suppress_positions_and_redecode(
                    model, tokenizer, gen_out, prefix_end, ranges, layer_idx, site, max_new_tokens,
                )
                pred_i = parse_answer(text)
                correct_i = pred_i is not None and abs(pred_i - gold) < 1e-4
                sweep_rows.append(dict(qi=qi, model=model_key, site=site, layer=layer_idx, condition=cond, correct=correct_i))
            print(f"[q{qi}] site={site} layer={layer_idx} done", flush=True)

    pd.DataFrame(sweep_rows).to_csv(os.path.join(out_dir, f"sweep_{model_key}_q{qi}.csv"), index=False)
    print(f"[q{qi}] SWEEP_DONE", flush=True)


def process_question_joint(model, tokenizer, qi, question, gold, joint_site, joint_layer,
                            max_new_tokens, baseline_max_new_tokens, model_key, out_dir):
    usable, info, gen_out, steps, answer_span = generate_baseline_and_steps(
        model, tokenizer, question, gold, baseline_max_new_tokens
    )
    if not usable:
        print(f"[q{qi}] joint skip (usable=False)", flush=True)
        pd.DataFrame([]).to_csv(os.path.join(out_dir, f"joint_{model_key}_q{qi}.csv"), index=False)
        return
    attr = compute_gradient_attribution(model, gen_out.clone(), answer_span)
    if not attr["residual"]:
        pd.DataFrame([]).to_csv(os.path.join(out_dir, f"joint_{model_key}_q{qi}.csv"), index=False)
        return
    combined = combined_step_scores(steps, attr["residual"], gen_out.shape[1])
    anchor_idxs, control_idxs = select_anchors_and_controls(steps, combined, n_anchors=2, n_controls=2)
    anchors = [steps[i] for i in anchor_idxs]
    controls = [steps[i] for i in control_idxs]
    prefix_end = max(s.tok_end for s in steps)

    joint_rows = []
    for cond, step_list in [("joint_anchor", anchors), ("joint_control", controls)]:
        ranges = [(s.tok_start, s.tok_end) for s in step_list]
        text = suppress_positions_and_redecode(
            model, tokenizer, gen_out, prefix_end, ranges, joint_layer, joint_site, max_new_tokens,
        )
        pred_i = parse_answer(text)
        correct_i = pred_i is not None and abs(pred_i - gold) < 1e-4
        joint_rows.append(dict(qi=qi, model=model_key, site=joint_site, layer=joint_layer, condition=cond, correct=correct_i))

    pd.DataFrame(joint_rows).to_csv(os.path.join(out_dir, f"joint_{model_key}_q{qi}.csv"), index=False)
    print(f"[q{qi}] JOINT_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["instruct", "thinking"], required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--question-index", type=int, required=True,
                     help="Which of the --n deterministically-sampled questions to run (single-question checkpointing unit).")
    ap.add_argument("--mode", choices=["sweep", "joint"], default="sweep")
    ap.add_argument("--layer-stride", type=int, default=4)
    ap.add_argument("--sites", nargs="+", default=["residual", "attention"])
    ap.add_argument("--joint-site", choices=["residual", "attention"])
    ap.add_argument("--joint-layer", type=int)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--baseline-max-new-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out-dir", default="/content/out")
    args = ap.parse_args()
    if args.mode == "joint" and (args.joint_site is None or args.joint_layer is None):
        ap.error("--mode joint requires --joint-site and --joint-layer")

    os.makedirs(args.out_dir, exist_ok=True)
    model, tokenizer = load_model_and_tokenizer(args.model)

    questions = load_gsm8k(args.n, args.seed)
    ex = questions[args.question_index]
    question, gold = ex["question"], parse_gold(ex["answer"])

    if args.mode == "sweep":
        layer_ids = layer_sweep_ids(model, args.layer_stride)
        print(f"num_hidden_layers={model.config.num_hidden_layers}, sweeping layers={layer_ids}", flush=True)
        process_question_sweep(
            model, tokenizer, args.question_index, question, gold, layer_ids, args.sites,
            args.max_new_tokens, args.baseline_max_new_tokens, args.model, args.out_dir,
        )
    else:
        process_question_joint(
            model, tokenizer, args.question_index, question, gold, args.joint_site, args.joint_layer,
            args.max_new_tokens, args.baseline_max_new_tokens, args.model, args.out_dir,
        )

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
