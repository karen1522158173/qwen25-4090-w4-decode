import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from w4_decode.packing import apply_recipe
from prompts import MAX_NEW_TOKENS, evaluate, judge, passed_ids, prepare


HOLDOUT_CASES = [
    ("ext_h01", "extraction", "原定 6 月 3 日发货，现改为 6 月 8 日。只输出新日期，格式 MM-DD。", "06-08"),
    ("ext_h02", "extraction", "告警原由陈楠跟进，现已移交给王敏。只输出现负责人的姓名。", "王敏"),
    ("ext_h03", "extraction", "订单 5208 的运单号为 SF602913。只输出运单号。", "SF602913"),
    ("ext_h04", "extraction", "登机口从 12 号改为 17 号。只输出新的登机口数字。", "17"),
    ("ext_h05", "extraction", "The service port changed from 8080 to 9090. Return only the current port number.", "9090"),
    ("ext_h06", "extraction", "报名截止时间是周三下午五点。只输出小时和分钟，采用 24 小时制 HH:MM。", "17:00"),
    ("ext_h07", "extraction", "本周值班表：周一是 leo，周二是 mira，周三是 jo。只输出周二的用户名。", "mira"),
    ("ext_h08", "extraction", "车从苏州出发，途经嘉兴，终点是杭州。只输出终点城市。", "杭州"),
    ("ext_h09", "extraction", "报价单旧编号 Q-198 已作废，新编号为 Q-314。只输出有效编号。", "Q-314"),
    ("ext_h10", "extraction", "The approved ticket code is KR-782. KR-231 was retired. Return the approved code alone.", "KR-782"),
    ("json_h01", "json", '直接输出 {"state":"done"}，第一字符为 {，最后一字符为 }。', {"state": "done"}),
    ("json_h02", "json", "用纯 JSON 表示库存。键 product 的值是茶叶，键 available 的字符串值是 yes。", {"product": "茶叶", "available": "yes"}),
    ("json_h03", "json", "只输出一个 JSON 数组，元素依次是字符串 north 和 south。不要加代码围栏。", ["north", "south"]),
    ("json_h04", "json", "Return a JSON object with exactly one key color and the string value green. No Markdown.", {"color": "green"}),
    ("json_h05", "json", "只输出 JSON 对象，键 city 对应东京，键 country 对应日本。不要解释。", {"city": "东京", "country": "日本"}),
    ("json_h06", "json", 'Return exactly this object as plain text: {"queue":"jobs","mode":"fifo"}.', {"queue": "jobs", "mode": "fifo"}),
    ("json_h07", "json", "从记录中生成 JSON：用户是 lin，权限是 viewer。字段名使用 user 和 role。只输出对象。", {"user": "lin", "role": "viewer"}),
    ("json_h08", "json", "输出只含一个字符串元素 amber 的 JSON 数组，首字符必须为 [。", ["amber"]),
    ("json_h09", "json", "Return just the JSON object for code X2 and reason timeout. Use the keys code and reason.", {"code": "X2", "reason": "timeout"}),
    ("json_h10", "json", "请输出一个可直接解析的 JSON 对象，键 event 的值为 launch，键 day 的值为 Friday。", {"event": "launch", "day": "Friday"}),
    ("math_h01", "arithmetic", "只输出数字：7 加 8 等于多少？", "15"),
    ("math_h02", "arithmetic", "只输出数字：16 减去 9 等于多少？", "7"),
    ("math_h03", "arithmetic", "每盒有 5 块饼干，7 盒一共有多少块？只输出数字。", "35"),
    ("math_h04", "arithmetic", "把 36 张卡片平均分给 4 人，每人多少张？只输出数字。", "9"),
    ("math_h05", "arithmetic", "只输出数字：3 乘以 8 再减去 2 等于多少？", "22"),
    ("math_h06", "arithmetic", "Two boxes each hold 6 pencils. Add 3 more pencils. How many in total? Output only the number.", "15"),
    ("math_h07", "arithmetic", "You have 17 stickers and give away 5. How many are left? Reply with the number alone.", "12"),
    ("math_h08", "arithmetic", "What is 42 divided by 7? Output only the number.", "6"),
    ("math_h09", "arithmetic", "已有 14 本书，又买了 7 本，送出 6 本后还有多少本？只输出数字。", "15"),
    ("math_h10", "arithmetic", "买 11 元的东西，付款 30 元，找零多少？只输出数字。", "19"),
]


def count_json_content(result):
    passed = 0
    for row in result["cases"].values():
        if row["task"] != "json":
            continue
        lines = row["text"].strip().splitlines()
        if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
            lines = lines[1:-1]
        passed += int(judge("json", "\n".join(lines), row["expected"]))
    return passed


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
    examples = prepare(tokenizer, HOLDOUT_CASES)

    mlp = model.model.layers[15].mlp
    gate_fp16 = mlp.gate_proj.weight.clone()
    up_fp16 = mlp.up_proj.weight.clone()

    originals = {i: (model.model.layers[i].mlp.gate_proj.weight.clone(),
                     model.model.layers[i].mlp.up_proj.weight.clone()) for i in range(12, 18)}
    results = {}
    print("Evaluating W0_fp16...", file=sys.stderr, flush=True)
    results["W0_fp16"] = evaluate(model, tokenizer, examples, stop_ids)

    print("Evaluating D_all_u4...", file=sys.stderr, flush=True)
    apply_recipe(model, args.weight_path)
    results["D_all_u4"] = evaluate(model, tokenizer, examples, stop_ids)

    print("Evaluating D_restore_15...", file=sys.stderr, flush=True)
    mlp.gate_proj.weight.copy_(gate_fp16)
    mlp.up_proj.weight.copy_(up_fp16)
    results["D_restore_15"] = evaluate(model, tokenizer, examples, stop_ids)

    for index, (gate, up) in originals.items():
        model.model.layers[index].mlp.gate_proj.weight.copy_(gate)
        model.model.layers[index].mlp.up_proj.weight.copy_(up)
    results["D_restore_12_17"] = evaluate(model, tokenizer, examples, stop_ids)

    for name, result in results.items():
        result["json_content_passed_after_optional_fence_removal"] = count_json_content(result)
        breakdown = ", ".join(
            f"{task}={score['passed']}/{score['total']}"
            for task, score in result["by_task"].items()
        )
        content = result["json_content_passed_after_optional_fence_removal"]
        print(
            f"{name}: {result['passed']}/{result['total']} ({breakdown}), JSON content={content}/10",
            file=sys.stderr,
        )

    w0 = passed_ids(results["W0_fp16"])
    d = passed_ids(results["D_all_u4"])
    mixed = passed_ids(results["D_restore_12_17"])
    comparisons = {
        "lost_vs_w0": sorted(w0 - mixed),
        "gained_vs_w0": sorted(mixed - w0),
        "recovered_vs_all_d": sorted(mixed - d),
        "lost_vs_all_d": sorted(d - mixed),
    }
    uncovered = [
        task for task, score in results["W0_fp16"]["by_task"].items()
        if score["passed"] == 0
    ]
    print(json.dumps(comparisons, ensure_ascii=False), file=sys.stderr)
    print(json.dumps({
        "holdout_count": len(HOLDOUT_CASES),
        "max_new_tokens": MAX_NEW_TOKENS,
        "fp16_uncovered_tasks": uncovered,
        "mixed_fp16_layers": list(range(12, 18)),
        "mixed_comparisons": comparisons,
        "results": results,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
