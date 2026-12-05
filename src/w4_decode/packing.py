import torch
from safetensors.torch import load_file


def pack_u4(q):
    return (q[..., 0::2] | (q[..., 1::2] << 4)).contiguous()


def unpack_u4(packed):
    return torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)


def quantize_a(weight):
    groups = weight.float().reshape(9728, 7, 128)
    bases = groups.amin(dim=-1, keepdim=True)
    scales = ((groups.amax(dim=-1, keepdim=True) - bases) / 15.0).clamp_min(1e-8)
    q = ((groups - bases) / scales).round().clamp(0, 15).to(torch.uint8)
    return {"q4b_wgt": pack_u4(q), "scales": scales.contiguous(), "bases": bases.contiguous()}


def quantize_b(weight):
    """Original B_zp_raw. Match the CPU float16 -> float32 export path."""
    w = weight.detach().cpu().half().float().reshape(9728, 7, 128)
    lo = w.amin(dim=-1, keepdim=True)
    hi = w.amax(dim=-1, keepdim=True)
    scale = (hi - lo).clamp_min(1e-5) / 15.0
    zero_point = (-lo / scale).round().clamp(0, 15)
    q = ((w / scale).round() + zero_point).clamp(0, 15).to(torch.uint8)
    return {"q4b_wgt": pack_u4(q), "scales": scale.contiguous(),
            "bases": (-(zero_point * scale)).contiguous()}

def apply_recipe(model, path):
    payload = load_file(str(path), device="cuda")
    if len(model.model.layers) != 24:
        raise RuntimeError("Expected 24 Qwen2 layers")

    for index, layer in enumerate(model.model.layers):
        prefix = f"layers.{index}."
        q = unpack_u4(payload[prefix + "q4b_wgt"]).float()
        restored = q * payload[prefix + "scales"] + payload[prefix + "bases"]
        gate, up = restored.reshape(9728, 896).half().split(4864, dim=0)
        layer.mlp.gate_proj.weight.copy_(gate)
        layer.mlp.up_proj.weight.copy_(up)
