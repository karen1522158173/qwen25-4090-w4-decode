import argparse
import json
from pathlib import Path

import torch
import triton
from safetensors import safe_open
from vllm.platforms import current_platform
from w4_decode.packing import unpack_u4, quantize_a
from w4_decode.kernels import gate_up_w2_m1, gate_up_w3_m1
from w4_decode.timing import CALLS_PER_ROUND, SAMPLE_ROUNDS, capture, measure


@torch.inference_mode()
def verify_projection(model_dir):
    with safe_open(
        str(model_dir / "model.safetensors"),
        framework="pt",
        device="cpu",
    ) as checkpoint:
        gate = checkpoint.get_tensor("model.layers.0.mlp.gate_proj.weight")
        up = checkpoint.get_tensor("model.layers.0.mlp.up_proj.weight")
        weight_w0 = torch.cat((gate, up), dim=0).to(device="cuda", dtype=torch.float16)

    # Recreate the historical A recipe in CPU arithmetic for this reference test.
    saved = quantize_a(torch.cat((gate, up)).half())
    saved = {key: value.cuda() for key, value in saved.items()}
    packed = saved["q4b_wgt"]
    scales = saved["scales"]
    bases = saved["bases"]

    n, k = weight_w0.shape
    if (n, k) != (9728, 896) or packed.shape != (n, 7, 64):
        raise RuntimeError("Unexpected gate_up_proj or U4 weight shape")
    if scales.shape != (n, 7, 1) or bases.shape != (n, 7, 1):
        raise RuntimeError("Unexpected U4 metadata shape")

    torch.manual_seed(42)
    x = torch.randn((1, k), device="cuda", dtype=torch.float16)
    y = torch.empty((1, n), device="cuda", dtype=torch.float16)
    weight_w0_t = weight_w0.t()

    rows_per_program = 4
    num_warps = 4

    def restore_w1():
        q = unpack_u4(packed).float()
        return (q * scales + bases).reshape_as(weight_w0).to(torch.float16)

    def run_w2(activation):
        gate_up_w2_m1[(triton.cdiv(n, rows_per_program),)](
            activation, packed, scales, bases, y, n, rows_per_program,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )

    reference_weight_t = restore_w1().t()
    reference = torch.empty_like(y)
    check_inputs = torch.randn((16, k), device="cuda", dtype=torch.float16)
    max_abs_error = 0.0

    # 第一次调用在这里编译，随后才采集 CUDA Graph。
    for activation in check_inputs.split(1):
        torch.mm(activation, reference_weight_t, out=reference)
        run_w2(activation)
        torch.testing.assert_close(y, reference, atol=1e-3, rtol=1e-3)
        error = (y.float() - reference.float()).abs().max().item()
        max_abs_error = max(max_abs_error, error)
    del reference_weight_t

    def run_w0():
        torch.mm(x, weight_w0_t, out=y)

    def run_w1():
        torch.mm(x, restore_w1().t(), out=y)

    w0 = measure(capture(run_w0))
    w1 = measure(capture(run_w1))
    w2 = measure(capture(lambda: run_w2(x)))

    return {
        "device": torch.cuda.get_device_name(),
        "triton_version": triton.__version__,
        "projection": "gate_up_proj",
        "layer": 0,
        "input_shape": list(x.shape),
        "calls_per_round": CALLS_PER_ROUND,
        "sample_rounds": SAMPLE_ROUNDS,
        "rows_per_program": rows_per_program,
        "num_warps": num_warps,
        "w2_matches_w1": True,
        "check_samples": check_inputs.shape[0],
        "max_abs_w2_vs_w1": max_abs_error,
        "w0_fp16": w0,
        "w1_online_dequant": w1,
        "w2_fused": w2,
        "w0_over_w2_p50": round(w0["p50_mean_us_per_call"] / w2["p50_mean_us_per_call"], 3),
        "w1_over_w2_p50": round(w1["p50_mean_us_per_call"] / w2["p50_mean_us_per_call"], 3),
    }


def verify_activation(weight_path):
    current_platform.import_kernels()
    silu_and_mul = torch.ops._C.silu_and_mul

    with safe_open(
        str(weight_path),
        framework="pt",
        device="cpu",
    ) as weights:
        packed = weights.get_tensor("layers.0.q4b_wgt").cuda()
        scales = weights.get_tensor("layers.0.scales").cuda()
        bases = weights.get_tensor("layers.0.bases").cuda()

    assert packed.shape == (9728, 7, 64) and packed.dtype == torch.uint8
    for metadata in (scales, bases):
        assert metadata.shape == (9728, 7, 1) and metadata.dtype == torch.float32

    torch.manual_seed(42)
    inputs = torch.randn((16, 896), device="cuda", dtype=torch.float16)
    gate_up = torch.empty((1, 9728), device="cuda", dtype=torch.float16)
    h_w2 = torch.empty((1, 4864), device="cuda", dtype=torch.float16)
    h_w3 = torch.empty_like(h_w2)

    # Detect whether the installed CUDA activation rounds SiLU before multiplying.
    gate_up.normal_()
    silu_and_mul(h_w2, gate_up)
    gate, up = gate_up.float().chunk(2, dim=-1)
    silu = gate / (1.0 + torch.exp(-gate))
    rounded = (silu.half().float() * up).half()
    unrounded = (silu * up).half()
    rounded_error = (rounded.float() - h_w2.float()).square().sum().item()
    unrounded_error = (unrounded.float() - h_w2.float()).square().sum().item()
    round_silu = True
    if not rounded_error < unrounded_error:
        raise RuntimeError("Installed SiluAndMul does not match the measured FP16 rounding rule")

    def run_w2(x):
        gate_up_w2_m1[(2432,)](
            x, packed, scales, bases, gate_up, 9728, 4,
            num_warps=4, enable_fp_fusion=False,
        )
        silu_and_mul(h_w2, gate_up)

    def run_w3(x):
        gate_up_w3_m1[(2432,)](
            x, packed, scales, bases, h_w3, round_silu,
            num_warps=4, enable_fp_fusion=False,
        )

    max_abs = 0.0
    for x in inputs.split(1):
        run_w2(x)
        run_w3(x)
        torch.testing.assert_close(h_w3, h_w2, rtol=2e-3, atol=1e-3)
        max_abs = max(max_abs, (h_w3.float() - h_w2.float()).abs().max().item())

    x = inputs[:1]
    w2 = measure(capture(lambda: run_w2(x)))
    w3 = measure(capture(lambda: run_w3(x)))
    w2_p50 = w2["p50_mean_us_per_call"]
    w3_p50 = w3["p50_mean_us_per_call"]

    result = {
        "device": torch.cuda.get_device_name(),
        "recipe": "D",
        "layer": 0,
        "input_shape": list(x.shape),
        "output_shape": list(h_w3.shape),
        "check_samples": len(inputs),
        "round_silu_before_multiply": round_silu,
        "max_abs_w3_vs_w2_plus_silu": max_abs,
        "w2_plus_silu": w2,
        "w3_fused": w3,
        "saved_us_p50": round(w2_p50 - w3_p50, 3),
        "w2_plus_silu_over_w3_p50": round(w2_p50 / w3_p50, 3),
    }

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--weight-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/microbench"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, report in (
        ("gate_up_layer0_w2_latency.json", verify_projection(args.model_dir)),
        ("gate_up_layer0_w3_latency.json", verify_activation(args.weight_path)),
    ):
        text = json.dumps(report, indent=2)
        (args.output_dir / filename).write_text(text + "\n", encoding="utf-8")
        print(text)
