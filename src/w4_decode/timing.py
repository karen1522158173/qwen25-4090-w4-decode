import math
from statistics import median

import torch


CALLS_PER_ROUND = 24
WARMUP_ROUNDS = 50
SAMPLE_ROUNDS = 100


def capture(operation):
    graph = torch.cuda.CUDAGraph()
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())

    with torch.cuda.stream(side_stream):
        for _ in range(CALLS_PER_ROUND):
            operation()

    torch.cuda.current_stream().wait_stream(side_stream)
    with torch.cuda.graph(graph, stream=side_stream):
        for _ in range(CALLS_PER_ROUND):
            operation()

    return graph


def measure(graph):
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(SAMPLE_ROUNDS)
    ]
    for start, end in events:
        start.record()
        end.record()
    torch.cuda.synchronize()

    for _ in range(WARMUP_ROUNDS):
        graph.replay()

    for start, end in events:
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()

    means_us = sorted(
        start.elapsed_time(end) * 1000 / CALLS_PER_ROUND
        for start, end in events
    )
    p95_index = math.ceil(0.95 * len(means_us)) - 1
    return {
        "p50_mean_us_per_call": round(median(means_us), 3),
        "p95_mean_us_per_call": round(means_us[p95_index], 3),
    }
