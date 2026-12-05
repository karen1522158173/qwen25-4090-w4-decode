import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

import argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.prompts import PROMPTS, decode, evaluate_recipe, prompt_ids
from w4_decode.packing import apply_recipe, pack_u4, quantize_b, unpack_u4

LAYERS = 24
CLIP_RATIOS = (0.98, 0.95, 0.90)

CALIBRATION_PROMPTS = [
    "把下面三项按时间排序，只输出排序结果：2025年4月，2023年9月，2024年1月。",
    "只提取金额和币种：订单共支付人民币 86.50 元，其中运费 6 元。",
    "只用一个词回答：文本“产品很耐用，物流也很快”的情感是正面还是负面？",
    "把周报内容浓缩为一句话：本周修复了登录超时，更新了告警阈值，周五完成灰度验证。",
    "只输出 JSON 数组，元素依次是字符串 alpha、beta 和 gamma。",
    "写一个简短礼貌的回复，确认已收到客户的退款申请。",
    "把这句话译成中文：The backup completed before the database was restarted.",
    "将这句话改成更正式的表达：这个功能我们下周再看看怎么上线。",
    "列出两个降低服务延迟的常见办法，每个办法用一句话说明。",
    "只输出数字：一盒装 12 支笔，买 3 盒后送出 8 支，还剩多少支？",
    "Return exactly two lowercase words for the colors in this text: a red car and a blue bus.",
    "Extract the order number and return it alone: Please follow up on order INV-2047 by Friday.",
    "Rewrite this sentence in plain English: The request was deferred pending confirmation.",
    "Summarize in one sentence: The service was restarted at 09:00. Error rates fell, and the team continued monitoring for an hour.",
    "Return a JSON object with the key status and the string value ready.",
    "Name one similarity and one difference between a queue and a stack.",
]


def save_atomic(tensors, path, metadata):
    temporary = path.with_suffix(".safetensors.tmp")
    save_file(tensors, str(temporary), metadata=metadata)
    temporary.replace(path)


def collect_moments(model, tokenizer, stop_ids, moment_file):
    sums = torch.zeros((2, LAYERS, 896), device="cuda", dtype=torch.float32)
    counts = [[0] * LAYERS for _ in range(2)]

    def make_hook(layer):
        def record(_module, args):
            x = args[0].reshape(-1, 896).float()
            # 单请求下，prefill 传入整个 prompt，decode 每次传入一个 token。
            phase = 0 if x.shape[0] > 1 else 1
            sums[phase, layer].add_(x.square().sum(dim=0))
            counts[phase][layer] += x.shape[0]

        return record

    handles = [
        block.mlp.register_forward_pre_hook(make_hook(layer))
        for layer, block in enumerate(model.model.layers)
    ]
    try:
        for prompt in CALIBRATION_PROMPTS:
            decode(model, prompt_ids(tokenizer, prompt), stop_ids, record_logits=False)
    finally:
        for handle in handles:
            handle.remove()

    token_counts = torch.tensor(counts, dtype=torch.int64)
    if (token_counts == 0).any():
        raise RuntimeError("Missing prefill or decode samples for at least one layer")

    moments = sums / token_counts.to(device="cuda", dtype=torch.float32).unsqueeze(-1)
    if not torch.isfinite(moments).all():
        raise RuntimeError("Non-finite activation moments")

    save_atomic(
        {
            "prefill_m2": moments[0].cpu(),
            "decode_m2": moments[1].cpu(),
            "token_counts": token_counts,
        },
        moment_file,
        {"phase_order": "prefill,decode"},
    )
    return moments.mean(dim=0), token_counts


def weighted_error(w, q, scale, base, importance):
    restored = (q.float() * scale + base).half().float()
    return ((restored - w).square() * importance).sum(dim=-1, keepdim=True)


def calibrate(model, importance, b_file, d_file):
    baseline = load_file(str(b_file), device="cuda")
    payload = {}
    choice_counts = torch.zeros(1 + len(CLIP_RATIOS), dtype=torch.int64)
    b_error = 0.0
    d_error = 0.0
    bit_mismatches = 0

    for index, layer in enumerate(model.model.layers):
        prefix = f"layers.{index}."
        gate = layer.mlp.gate_proj.weight
        up = layer.mlp.up_proj.weight
        w = torch.cat((gate, up), dim=0).float().reshape(9728, 7, 128)
        importance_row = importance[index].reshape(1, 7, 128)
        lo = w.amin(dim=-1, keepdim=True).clamp_max(0)
        hi = w.amax(dim=-1, keepdim=True).clamp_min(0)

        best_q = unpack_u4(baseline[prefix + "q4b_wgt"])
        best_scale = baseline[prefix + "scales"]
        best_base = baseline[prefix + "bases"]
        best_error = weighted_error(w, best_q, best_scale, best_base, importance_row)
        choices = torch.zeros_like(best_scale, dtype=torch.int64)
        b_error += best_error.sum().item()

        for choice, ratio in enumerate(CLIP_RATIOS, start=1):
            clip_lo = lo * ratio
            clip_hi = hi * ratio
            scale = (clip_hi - clip_lo).clamp_min(1e-5) / 15.0
            zero = (-clip_lo / scale).round().clamp(0, 15)
            q = ((w / scale).round() + zero).clamp(0, 15).to(torch.uint8)
            base = -(zero * scale)
            error = weighted_error(w, q, scale, base, importance_row)

            take = error < best_error
            best_error = torch.where(take, error, best_error)
            best_q = torch.where(take, q, best_q)
            best_scale = torch.where(take, scale, best_scale)
            best_base = torch.where(take, base, best_base)
            choices = torch.where(take, choice, choices)

        d_error += best_error.sum().item()
        choice_counts += torch.bincount(
            choices.reshape(-1), minlength=choice_counts.numel(),
        ).cpu()

        q_float = best_q.float()
        zero = (-best_base / best_scale).round()
        native = ((q_float - zero) * best_scale).half()
        w2 = (q_float * best_scale + best_base).half()
        bit_mismatches += (native.view(torch.int16) != w2.view(torch.int16)).sum().item()

        payload[prefix + "q4b_wgt"] = pack_u4(best_q).cpu()
        payload[prefix + "scales"] = best_scale.contiguous().cpu()
        payload[prefix + "bases"] = best_base.contiguous().cpu()

    save_atomic(payload, d_file, {
        "format": "affine_u4_even_low",
        "group_size": "128",
        "recipe": "D_zp_activation_clipped",
    })
    return {
        "groups_by_choice": dict(zip(
            ("B_original", "clip_0.98", "clip_0.95", "clip_0.90"),
            choice_counts.tolist(),
        )),
        "b_weighted_error": b_error,
        "d_weighted_error": d_error,
        "weighted_error_reduction_pct": 100 * (b_error - d_error) / b_error,
        "native_vs_w2_fp16_bit_mismatches": bit_mismatches,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Build B and calibrated D from a local HF checkpoint")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    b_file = args.output_dir / "gate_up_24layers_u4_zp_raw_g128.safetensors"
    d_file = args.output_dir / "gate_up_24layers_u4_zp_calibrated_g128.safetensors"
    moment_file = args.output_dir / "gate_up_calibration_m2.safetensors"
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=torch.float16,
        attn_implementation="eager",
        local_files_only=True,
    ).to("cuda").eval()
    if len(model.model.layers) != LAYERS:
        raise RuntimeError("Expected 24 Qwen2 layers")

    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [])

    print("Collecting FP16 activations...", file=sys.stderr)
    importance, token_counts = collect_moments(model, tokenizer, stop_ids, moment_file)
    print("Searching clip ranges and exporting D...", file=sys.stderr)
    b_payload = {}
    for index, block in enumerate(model.model.layers):
        matrix = torch.cat((block.mlp.gate_proj.weight, block.mlp.up_proj.weight))
        for key, tensor in quantize_b(matrix).items():
            b_payload[f"layers.{index}.{key}"] = tensor
    save_atomic(b_payload, b_file, {"format": "affine_u4_even_low", "group_size": "128", "recipe": "B_zp_raw"})
    del b_payload
    calibration = calibrate(model, importance, b_file, d_file)

    baseline = []
    for name, prompt in PROMPTS:
        ids = prompt_ids(tokenizer, prompt)
        tokens, logits = decode(model, ids, stop_ids)
        baseline.append((name, ids, tokens, logits))

    results = {}
    for name, path in (
        ("B_zp_raw", b_file),
        ("D_zp_activation_clipped", d_file),
    ):
        print(f"Evaluating {name}...", file=sys.stderr)
        apply_recipe(model, path)
        results[name] = evaluate_recipe(model, tokenizer, baseline, stop_ids)

    report = json.dumps({
        "calibration_prompts": len(CALIBRATION_PROMPTS),
        "prefill_tokens_layer0": token_counts[0, 0].item(),
        "decode_tokens_layer0": token_counts[1, 0].item(),
        "phase_weights": {"prefill": 0.5, "decode": 0.5},
        "activation_stats_file": str(moment_file),
        "d_weight_file": str(d_file),
        "calibration": calibration,
        "regression_results": results,
    }, ensure_ascii=False, indent=2)
    (args.output_dir / "gate_up_d_calibration_quality.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
