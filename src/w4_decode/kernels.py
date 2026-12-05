import triton
import triton.language as tl


@triton.jit
def gate_up_w2_m1(X, Packed, Scales, Bases, Y, N: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    group = tl.arange(0, 8)
    byte = tl.arange(0, 64)

    # 文件里每行只有 7 组，第 8 组用掩码屏蔽。
    row_group = row[:, None] * 7 + group[None, :]
    valid = (row[:, None] < N) & (group[None, :] < 7)
    packed_offset = row_group[:, :, None] * 64 + byte[None, None, :]
    packed = tl.load(Packed + packed_offset, valid[:, :, None], other=0).to(tl.int32)
    scale = tl.load(Scales + row_group, valid, other=0)[:, :, None]
    base = tl.load(Bases + row_group, valid, other=0)[:, :, None]

    q_even = (packed & 0x0F).to(tl.float32)
    q_odd = (packed >> 4).to(tl.float32)
    w_even = tl.cast(q_even * scale + base, tl.float16, fp_downcast_rounding="rtne")
    w_odd = tl.cast(q_odd * scale + base, tl.float16, fp_downcast_rounding="rtne")

    k_even = group[:, None] * 128 + byte[None, :] * 2
    x_even = tl.load(X + k_even, group[:, None] < 7, other=0).to(tl.float32)
    x_odd = tl.load(X + k_even + 1, group[:, None] < 7, other=0).to(tl.float32)

    pairs = w_even.to(tl.float32) * x_even[None, :, :]
    pairs += w_odd.to(tl.float32) * x_odd[None, :, :]
    group_sums = tl.sum(pairs, axis=2)
    result = tl.sum(group_sums, axis=1)
    tl.store(Y + row, tl.cast(result, tl.float16, fp_downcast_rounding="rtne"), row < N)


@triton.jit
def gate_up_w3_m1(X, Packed, Scales, Bases, H, ROUND_SILU: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, 4)

    # Each program handles gate[i], up[i], gate[i+1], up[i+1].
    row = 2 * pid + lane // 2 + (lane % 2) * 4864
    group = tl.arange(0, 8)
    byte = tl.arange(0, 64)
    row_group = row[:, None] * 7 + group[None, :]
    valid_group = group < 7

    offset = row_group[:, :, None] * 64 + byte[None, None, :]
    packed = tl.load(
        Packed + offset, valid_group[None, :, None], other=0
    ).to(tl.int32)
    scale = tl.load(
        Scales + row_group, valid_group[None, :], other=0
    )[:, :, None]
    base = tl.load(
        Bases + row_group, valid_group[None, :], other=0
    )[:, :, None]

    q_even = (packed & 15).to(tl.float32)
    q_odd = (packed >> 4).to(tl.float32)
    w_even = tl.cast(q_even * scale + base, tl.float16, fp_downcast_rounding="rtne")
    w_odd = tl.cast(q_odd * scale + base, tl.float16, fp_downcast_rounding="rtne")

    k_even = group[:, None] * 128 + byte[None, :] * 2
    x_even = tl.load(X + k_even, valid_group[:, None], other=0).to(tl.float32)
    x_odd = tl.load(X + k_even + 1, valid_group[:, None], other=0).to(tl.float32)

    products = (
        w_even.to(tl.float32) * x_even[None, :, :]
        + w_odd.to(tl.float32) * x_odd[None, :, :]
    )
    dot = tl.sum(tl.sum(products, axis=2), axis=1)
    gate, up = tl.split(tl.reshape(dot, (2, 2)))

    # Match the FP16 gate and up outputs of the two-kernel path.
    gate = tl.cast(gate, tl.float16, fp_downcast_rounding="rtne").to(tl.float32)
    up = tl.cast(up, tl.float16, fp_downcast_rounding="rtne").to(tl.float32)
    silu = gate / (1.0 + tl.exp(-gate))
    if ROUND_SILU:
        silu = tl.cast(silu, tl.float16, fp_downcast_rounding="rtne").to(tl.float32)

    h = tl.cast(silu * up, tl.float16, fp_downcast_rounding="rtne")
    tl.store(H + 2 * pid + tl.arange(0, 2), h)
