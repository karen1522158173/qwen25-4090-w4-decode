import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

import aiohttp
import numpy as np
from transformers import AutoTokenizer


TRIGGER_TOKEN = 32
WINDOW_END_TOKEN = 56
PAIRS = 30
WARMUP_PAIRS = 3


async def completion(session, base_url, prompt, output_len, trigger=None):
    payload = {
        "model": "qwen25-w4lab",
        "prompt": prompt,
        "max_tokens": output_len,
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    sent_at = perf_counter()
    events = []
    seen = 0
    usage = None
    done = False

    async with session.post(
        base_url.rstrip("/") + "/v1/completions", json=payload
    ) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {await response.text()}")

        async for line in response.content:
            received_at = perf_counter()
            if not line.startswith(b"data:"):
                continue
            body = line[5:].strip()
            if body == b"[DONE]":
                done = True
                break

            chunk = json.loads(body)
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            usage = chunk.get("usage") or usage
            choices = chunk.get("choices", [])
            count = len(choices[0].get("token_ids") or []) if choices else 0
            if count:
                seen += count
                events.append((seen, received_at, count))
                if trigger is not None and seen - count < TRIGGER_TOKEN <= seen:
                    trigger.set()

    if (
        not done or seen != output_len or usage is None
        or usage["prompt_tokens"] != len(prompt)
        or usage["completion_tokens"] != output_len
    ):
        raise RuntimeError(f"Incomplete or unexpected stream: tokens={seen}, usage={usage}")
    return sent_at, events


async def one_case(session, base_url, short_prompt, long_prompt=None):
    if long_prompt is None:
        short_start, short_events = await completion(session, base_url, short_prompt, 128)
    else:
        trigger = asyncio.Event()

        async def inject_long():
            await trigger.wait()
            return await completion(session, base_url, long_prompt, 1)

        async with asyncio.TaskGroup() as tasks:
            short = tasks.create_task(completion(session, base_url, short_prompt, 128, trigger))
            long = tasks.create_task(inject_long())

        short_start, short_events = short.result()
        long_start, long_events = long.result()

    intervals = [
        (index, previous_at, at, (at - previous_at) * 1000)
        for (_, previous_at, _), (index, at, _) in zip(short_events, short_events[1:])
    ]
    result = {
        "short_ttft_ms": (short_events[0][1] - short_start) * 1000,
        "short_itl_ms": [gap for _, _, _, gap in intervals],
        "short_window_itl_ms": [
            gap for index, _, _, gap in intervals
            if TRIGGER_TOKEN < index <= WINDOW_END_TOKEN
        ],
        "short_multi_token_events": sum(count > 1 for _, _, count in short_events),
    }

    if long_prompt is not None:
        long_first = long_events[0][1]
        if not short_events[0][1] < long_start < short_events[-1][1]:
            raise RuntimeError("The long request was not sent during short decode")
        result.update({
            "long_ttft_ms": (long_first - long_start) * 1000,
            "long_sent_after_short_token": max(
                index for index, at, _ in short_events if at <= long_start
            ),
            "overlapping_short_intervals": sum(
                previous_at < long_first and at > long_start
                for _, previous_at, at, _ in intervals
            ),
        })
    return result


def percentiles(values):
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {
        "samples": len(values),
        "p50": round(float(p50), 4),
        "p95": round(float(p95), 4),
        "p99": round(float(p99), 4),
    }


def make_prompt(tokenizer, text, length):
    ids = tokenizer.encode(text, add_special_tokens=False)
    repeats = (length + len(ids) - 1) // len(ids)
    return (ids * repeats)[:length]


async def main(args):
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir,
        local_files_only=True,
    )
    short_prompt = make_prompt(
        tokenizer, "The following notes describe a language model decoding experiment. ", 128
    )
    long_prompt = make_prompt(
        tokenizer, "The report records input length, token timing, and batch scheduling. ", 3072
    )
    trials = {"short_only": [], "mixed": []}

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=60),
        connector=aiohttp.TCPConnector(limit=2),
    ) as session:
        for pair in range(WARMUP_PAIRS + PAIRS):
            order = ("short_only", "mixed") if pair % 2 == 0 else ("mixed", "short_only")
            for label in order:
                load = long_prompt if label == "mixed" else None
                result = await one_case(session, args.base_url, short_prompt, load)
                if pair >= WARMUP_PAIRS:
                    trials[label].append(result)

    summary = {}
    for label, rows in trials.items():
        summary[label] = {
            "short_requests": len(rows),
            "short_ttft_ms": percentiles([r["short_ttft_ms"] for r in rows]),
            "short_itl_ms": percentiles([gap for r in rows for gap in r["short_itl_ms"]]),
            "short_window_itl_ms": percentiles([
                gap for r in rows for gap in r["short_window_itl_ms"]
            ]),
            "short_multi_token_events": sum(r["short_multi_token_events"] for r in rows),
        }

    mixed = trials["mixed"]
    summary["mixed"].update({
        "long_ttft_ms": percentiles([r["long_ttft_ms"] for r in mixed]),
        "overlap_pairs": sum(r["overlapping_short_intervals"] > 0 for r in mixed),
        "long_sent_after_short_token": percentiles([
            r["long_sent_after_short_token"] for r in mixed
        ]),
    })

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "short_input_tokens": len(short_prompt),
        "short_output_tokens": 128,
        "long_input_tokens": len(long_prompt),
        "long_output_tokens": 1,
        "trigger_token": TRIGGER_TOKEN,
        "window_end_token": WINDOW_END_TOKEN,
        "warmup_pairs": WARMUP_PAIRS,
        "summary": summary,
        "trials": trials,
    }
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(summary, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--output", type=Path, default=Path("runs/mixed_load.json"))
    asyncio.run(main(parser.parse_args()))
