from collections import Counter
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from w4_decode.packing import apply_recipe
from prompts import MAX_NEW_TOKENS, evaluate, judge, passed_ids, prepare

RESTORE = tuple(range(12, 18))

PAIRS = [
    ("quote", "QF-206", "QF-583", "旧报价编号 QF-206 已作废。", "当前有效报价编号是 QF-583。", "只输出当前有效的报价编号。"),
    ("shipment", "SHP-417", "SHP-692", "旧发运单号 SHP-417 已取消。", "现行发运单号是 SHP-692。", "只输出现在使用的发运单号。"),
    ("incident", "INC-570", "INC-281", "Incident INC-570 was superseded.", "The active incident is INC-281.", "Return only the active incident ID."),
    ("build", "v3.4.2", "v3.6.1", "版本 v3.4.2 已下线。", "当前上线版本是 v3.6.1。", "只输出当前上线版本号。"),
    ("owner", "赵凯", "刘欣", "赵凯是原负责人，现已移交。", "现在的负责人是刘欣。", "只输出当前负责人姓名。"),
    ("date", "04-21", "04-24", "原定交付日期 04-21 已取消。", "新的交付日期是 04-24。", "只输出新的交付日期，格式 MM-DD。"),
    ("room", "C-204", "D-518", "The old booking for room C-204 was cancelled.", "The confirmed room is D-518.", "Return only the confirmed room code."),
    ("port", "8081", "8443", "旧服务端口 8081 已停用。", "当前服务端口是 8443。", "只输出当前端口数字。"),
    ("destination", "深圳", "佛山", "原定送达城市深圳已取消。", "现在的目的地是佛山。", "只输出当前目的地城市。"),
    ("seat", "08C", "21F", "The earlier seat assignment 08C is void.", "Your assigned seat is now 21F.", "Return only the current seat number."),
]
ORDERS = ("old_first", "new_first")


def build_cases():
    examples = []
    metadata = {}
    for pair_id, old, new, old_fact, new_fact, instruction in PAIRS:
        for order, facts in (
            ("old_first", (old_fact, new_fact)),
            ("new_first", (new_fact, old_fact)),
        ):
            case_id = f"{pair_id}_{order}"
            prompt = " ".join((*facts, instruction))
            examples.append((case_id, "extraction", prompt, new))
            metadata[case_id] = {"old": old, "new": new, "order": order}
    return examples, metadata


def output_kind(text, old, new):
    text = text.strip()
    if text == new:
        return "correct"
    if text == old:
        return "old_only"
    if old in text and new in text:
        return "both_values"
    if old in text:
        return "old_with_extra"
    if new in text:
        return "new_with_extra"
    return "other"


def summarize(result, metadata):
    by_order = {order: {"passed": 0, "total": 0} for order in ORDERS}
    kinds = Counter()
    for case_id, row in result["cases"].items():
        info = metadata[case_id]
        kind = output_kind(row["text"], info["old"], info["new"])
        row["output_kind"] = kind
        kinds[kind] += 1

        counts = by_order[info["order"]]
        counts["passed"] += int(row["correct"])
        counts["total"] += 1

    pairs_passed = sum(
        all(result["cases"][f"{pair[0]}_{order}"]["correct"] for order in ORDERS)
        for pair in PAIRS
    )
    return {
        "strict": [result["passed"], result["total"]],
        "by_order": by_order,
        "pairs_both_correct": [pairs_passed, len(PAIRS)],
        "output_kinds": dict(kinds),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--weight-path", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir,
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=torch.float16,
        attn_implementation="eager",
        local_files_only=True,
    ).to("cuda").eval()

    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [])
    examples, metadata = build_cases()
    prepared = prepare(tokenizer, examples)

    layers = model.model.layers
    originals = {
        index: (
            layers[index].mlp.gate_proj.weight.clone(),
            layers[index].mlp.up_proj.weight.clone(),
        )
        for index in RESTORE
    }

    print("Evaluating W0_fp16...", file=sys.stderr, flush=True)
    w0 = evaluate(model, tokenizer, prepared, stop_ids)

    print("Evaluating D_restore_12_17...", file=sys.stderr, flush=True)
    apply_recipe(model, args.weight_path)
    for index, (gate, up) in originals.items():
        layers[index].mlp.gate_proj.weight.copy_(gate)
        layers[index].mlp.up_proj.weight.copy_(up)
    mixed = evaluate(model, tokenizer, prepared, stop_ids)

    results = {"W0_fp16": w0, "D_restore_12_17": mixed}
    summaries = {name: summarize(result, metadata) for name, result in results.items()}
    lost = sorted(passed_ids(w0) - passed_ids(mixed))
    gained = sorted(passed_ids(mixed) - passed_ids(w0))

    for name, summary in summaries.items():
        print(name, json.dumps(summary, ensure_ascii=False), file=sys.stderr)
    for case_id in lost:
        row = mixed["cases"][case_id]
        detail = {
            "expected": row["expected"],
            "mixed": row["text"],
            "kind": row["output_kind"],
        }
        print(case_id, json.dumps(detail, ensure_ascii=False), file=sys.stderr)
    print(
        json.dumps({"lost_vs_w0": lost, "gained_vs_w0": gained}, ensure_ascii=False),
        file=sys.stderr,
    )

    print(json.dumps({
        "fp16_layers": list(RESTORE),
        "summaries": summaries,
        "lost_vs_w0": lost,
        "gained_vs_w0": gained,
        "cases": {
            case_id: {"prompt": prompt, **metadata[case_id]}
            for case_id, _, prompt, _ in examples
        },
        "results": results,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
