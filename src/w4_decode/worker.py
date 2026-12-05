import os

import torch
from safetensors import safe_open
from torch import nn
from vllm.v1.worker.gpu_worker import Worker

from .kernels import gate_up_w2_m1, gate_up_w3_m1


class GateUpDecodeMLP(nn.Module):
    def __init__(self, mlp, packed, scales, bases, variant, layer_id):
        super().__init__()
        self.gate_up_proj = mlp.gate_up_proj
        self.act_fn = mlp.act_fn
        self.down_proj = mlp.down_proj
        self.variant = variant
        self.layer_id = layer_id

        self.register_buffer("packed", packed, persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        self.register_buffer("bases", bases, persistent=False)

    def forward(self, x):
        if x.shape == (1, 896):
            x = x.contiguous()
            h = torch.empty((1, 4864), dtype=x.dtype, device=x.device)
            if self.variant == "w2":
                gate_up = torch.empty((1, 9728), dtype=x.dtype, device=x.device)
                gate_up_w2_m1[(2432,)](
                    x, self.packed, self.scales, self.bases, gate_up, 9728, 4,
                    num_warps=4, enable_fp_fusion=False,
                )
                torch.ops._C.silu_and_mul(h, gate_up)
            else:
                gate_up_w3_m1[(2432,)](
                    x, self.packed, self.scales, self.bases, h, True,
                    num_warps=4, enable_fp_fusion=False,
                )

            if self.layer_id == 0 and torch.cuda.is_current_stream_capturing():
                print(f"[w4-decode] captured branch={self.variant} M=1", flush=True)
        else:
            gate_up, _ = self.gate_up_proj(x)
            h = self.act_fn(gate_up)

        output, _ = self.down_proj(h)
        return output


class W4DecodeWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        variant = os.environ["W4_DECODE_VARIANT"]
        if variant not in ("w2", "w3"):
            raise ValueError(f"Unknown W4 variant: {variant}")
        self.install_gate_up(variant)

    @torch.inference_mode()
    def install_gate_up(self, variant):
        layers = self.get_model().model.layers
        selection = os.environ.get("W4_LAYERS")
        layer_ids = ([int(item) for item in selection.split(",")] if selection is not None
                     else [*range(12), *range(18, 24)])
        if len(set(layer_ids)) != len(layer_ids) or any(i < 0 or i >= 24 for i in layer_ids):
            raise ValueError("W4_LAYERS must list distinct layer indices in [0, 23]")
        if len(layers) != 24:
            raise ValueError("Expected the 24-layer Qwen2.5-0.5B model")

        with safe_open(
            os.environ["W4_WEIGHT_PATH"],
            framework="pt",
            device="cpu",
        ) as source:
            for layer_id in layer_ids:
                mlp = layers[layer_id].mlp
                weight = mlp.gate_up_proj.weight
                if weight.shape != (9728, 896) or weight.dtype != torch.float16:
                    raise ValueError(f"Unexpected gate/up weight in layer {layer_id}")

                packed, scales, bases = (
                    source.get_tensor(f"layers.{layer_id}.{key}").to(weight.device)
                    for key in ("q4b_wgt", "scales", "bases")
                )

                # Prepare the same FP16 fallback for both variants.
                codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
                dequantized = (codes.float() * scales + bases).reshape(9728, 896)
                weight.copy_(dequantized)

                layers[layer_id].mlp = GateUpDecodeMLP(
                    mlp, packed, scales, bases, variant, layer_id
                )

        print(f"[w4-decode] variant={variant} u4_layers={layer_ids}", flush=True)
