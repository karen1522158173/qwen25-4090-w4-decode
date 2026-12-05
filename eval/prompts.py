import json

import torch
import torch.nn.functional as F


MAX_NEW_TOKENS = 32
PROMPTS = [
    ("arithmetic", "只输出数字：18 乘以 7 再减去 5 等于多少？"),
    ("extraction", "会议从周二上午改到周五下午三点。只输出新的会议时间。"),
    ("translation", "把这句话译成英文，只输出译文：实验结果需要重复验证。"),
    ("json", "只输出一个 JSON 对象。city 的值是上海，country 的值是中国。"),
    ("summary", "用一句话总结：实验室先测量了原模型，然后更换推理算子。重复三次后，所有测量都显示延迟下降。"),
    ("english", "A shelf has 8 red books and 5 blue books. Three red books are removed. How many books remain? Reply with only the number."),
]


def decode(model, prompt_ids, stop_ids, forced_tokens=None, record_logits=True):
    tokens = []
    trace = []
    step_input = prompt_ids
    cache = None
    steps = MAX_NEW_TOKENS if forced_tokens is None else len(forced_tokens)

    for step in range(steps):
        result = model(
            input_ids=step_input,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        logits = result.logits[0, -1]
        if record_logits:
            trace.append(logits.float().cpu())

        token = logits.argmax().item() if forced_tokens is None else forced_tokens[step]
        tokens.append(token)
        if forced_tokens is None and token in stop_ids:
            break

        cache = result.past_key_values
        step_input = prompt_ids.new_tensor([[token]])

    return tokens, trace


def compare_logits(w0_trace, w4_trace):
    if not w0_trace:
        return {"steps": 0, "top1_matches": 0}

    w0 = torch.stack(w0_trace)
    w4 = torch.stack(w4_trace)
    return {
        "steps": w0.shape[0],
        "top1_matches": (w0.argmax(dim=-1) == w4.argmax(dim=-1)).sum().item(),
        "mean_cosine": F.cosine_similarity(w0, w4, dim=-1).mean().item(),
        "max_abs_logit_diff": (w0 - w4).abs().max().item(),
    }


def prompt_ids(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=False,
    ).to("cuda")


def prepare(tokenizer, examples):
    return [
        (case_id, task, prompt_ids(tokenizer, prompt), expected)
        for case_id, task, prompt, expected in examples
    ]


def judge(task, text, expected):
    if expected is None:
        return None
    if task == "json":
        try:
            return json.loads(text) == expected
        except json.JSONDecodeError:
            return False
    return text.strip() == expected


def evaluate(model, tokenizer, examples, stop_ids):
    cases = {}
    by_task = {}
    for case_id, task, ids, expected in examples:
        tokens, _ = decode(model, ids, stop_ids, record_logits=False)
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        correct = judge(task, text, expected)
        cases[case_id] = {
            "task": task,
            "expected": expected,
            "text": text,
            "correct": correct,
        }

        if correct is not None:
            counts = by_task.setdefault(task, {"passed": 0, "total": 0})
            counts["passed"] += int(correct)
            counts["total"] += 1

    return {
        "passed": sum(counts["passed"] for counts in by_task.values()),
        "total": sum(counts["total"] for counts in by_task.values()),
        "by_task": by_task,
        "cases": cases,
    }


def passed_ids(result):
    return {
        case_id
        for case_id, row in result["cases"].items()
        if row["correct"] is True
    }


def evaluate_recipe(model, tokenizer, baseline, stop_ids):
    cases = []
    for name, ids, w0_tokens, w0_logits in baseline:
        _, logits = decode(model, ids, stop_ids, forced_tokens=w0_tokens)
        tokens, _ = decode(model, ids, stop_ids, record_logits=False)
        cases.append({
            "case": name,
            "prefill": compare_logits(w0_logits[:1], logits[:1]),
            "decode_fixed_history": compare_logits(w0_logits[1:], logits[1:]),
            "greedy_tokens_exact": tokens == w0_tokens,
            "text": tokenizer.decode(tokens, skip_special_tokens=True),
        })

    return {
        "prefill_top1_matches": sum(c["prefill"]["top1_matches"] for c in cases),
        "decode_top1_matches": sum(c["decode_fixed_history"]["top1_matches"] for c in cases),
        "decode_steps_compared": sum(c["decode_fixed_history"]["steps"] for c in cases),
        "greedy_exact_cases": sum(c["greedy_tokens_exact"] for c in cases),
        "cases": cases,
    }
