import argparse
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open
from vllm.platforms import current_platform

from w4_decode.timing import capture, measure
from w4_decode.kernels import gate_up_w2_m1
from w4_decode.kernels import gate_up_w3_m1


def summarize(runs, layer_count):
    p50_runs = [run["p50_mean_us_per_call"] for run in runs]
    p95_runs = [run["p95_mean_us_per_call"] for run in runs]
    p50 = median(p50_runs)
    p95 = median(p95_runs)
    return {
        "p50_us_per_rotation": p50,
        "p95_us_per_rotation": p95,
        "p50_mean_us_per_layer": round(p50 / layer_count, 3),
        "p95_mean_us_per_layer": round(p95 / layer_count, 3),
        "p50_runs_us_per_rotation": p50_runs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weight-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/gate_up_rotate18_w2_w3.json"))
    args = parser.parse_args()
    current_platform.import_kernels()
    silu_and_mul = torch.ops._C.silu_and_mul
    layer_ids = [*range(12), *range(18, 24)]

    with safe_open(
        str(args.weight_path),
        framework="pt",
        device="cpu",
    ) as source:
        weights = [
            tuple(
                source.get_tensor(f"layers.{layer_id}.{name}").cuda()
                for name in ("q4b_wgt", "scales", "bases")
            )
            for layer_id in layer_ids
        ]

    payload_bytes = sum(
        tensor.numel() * tensor.element_size()
        for layer_weights in weights
        for tensor in layer_weights
    )

    torch.manual_seed(42)
    inputs = torch.randn(
        (len(layer_ids), 4, 1, 896), device="cuda", dtype=torch.float16
    )
    gate_up = torch.empty((1, 9728), device="cuda", dtype=torch.float16)
    h_w2 = torch.empty((1, 4864), device="cuda", dtype=torch.float16)
    h_w3 = torch.empty_like(h_w2)

    def run_w2(x, layer_weights):
        packed, scales, bases = layer_weights
        gate_up_w2_m1[(2432,)](
            x, packed, scales, bases, gate_up, 9728, 4,
            num_warps=4, enable_fp_fusion=False,
        )
        silu_and_mul(h_w2, gate_up)

    def run_w3(x, layer_weights):
        packed, scales, bases = layer_weights
        gate_up_w3_m1[(2432,)](
            x, packed, scales, bases, h_w3, True,
            num_warps=4, enable_fp_fusion=False,
        )

    max_abs_by_layer = {}
    for layer_id, layer_weights, layer_inputs in zip(layer_ids, weights, inputs):
        max_abs = 0.0
        for x in layer_inputs:
            run_w2(x, layer_weights)
            run_w3(x, layer_weights)
            torch.testing.assert_close(
                h_w3, h_w2, rtol=2e-3, atol=1e-3,
                msg=lambda message: f"layer {layer_id}: {message}",
            )
            max_abs = max(max_abs, (h_w3.float() - h_w2.float()).abs().max().item())
        max_abs_by_layer[layer_id] = max_abs

    rotation = [(layer_inputs[0], w) for layer_inputs, w in zip(inputs, weights)]

    def run_rotation(operation):
        for x, layer_weights in rotation:
            operation(x, layer_weights)

    graph_w2 = capture(lambda: run_rotation(run_w2))
    graph_w3 = capture(lambda: run_rotation(run_w3))

    graphs = {"w2": graph_w2, "w3": graph_w3}
    runs = {"w2": [], "w3": []}
    for order in (("w2", "w3"), ("w3", "w2"), ("w2", "w3")):
        for name in order:
            runs[name].append(measure(graphs[name]))

    w2 = summarize(runs["w2"], len(layer_ids))
    w3 = summarize(runs["w3"], len(layer_ids))
    w2_p50 = w2["p50_us_per_rotation"]
    w3_p50 = w3["p50_us_per_rotation"]

    result = {
        "device": torch.cuda.get_device_name(),
        "recipe": "D",
        "u4_layers": layer_ids,
        "u4_payload_mib": round(payload_bytes / 2**20, 3),
        "check_samples_per_layer": inputs.shape[1],
        "max_abs_by_layer": max_abs_by_layer,
        "max_abs_w3_vs_w2_plus_silu": max(max_abs_by_layer.values()),
        "w2_plus_silu": w2,
        "w3_fused": w3,
        "saved_us_per_rotation_p50": round(w2_p50 - w3_p50, 3),
        "w2_plus_silu_over_w3_p50": round(w2_p50 / w3_p50, 3),
    }
    report = json.dumps(result, indent=2) + "\n"
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(report, encoding="utf-8")
    temporary.replace(output)
    print(report, end="")


if __name__ == "__main__":
    main()
