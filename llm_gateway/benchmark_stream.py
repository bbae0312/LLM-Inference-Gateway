"""Compare direct Ollama streaming with gateway SSE streaming."""

import argparse
import asyncio
import json
import math
import platform
from pathlib import Path
from statistics import median, mean
from time import perf_counter

import httpx


MODEL = "qwen3:8b"
GATEWAY = "http://127.0.0.1:8000"
OLLAMA = "http://127.0.0.1:11434"


async def request(client, mode, index):
    prompt = f"Give one short English sentence using the number {index}."
    start = perf_counter()
    first = None
    last = None
    tokens = None
    queue_ms = None
    completed = False
    output = []

    if mode == "gateway":
        url = GATEWAY + "/generate/stream"
        payload = {"prompt": prompt}
    else:
        url = OLLAMA + "/api/generate"
        payload = {
            "model": MODEL,
            "prompt": prompt,
            "stream": True,
            "think": False,
            "options": {
                "num_predict": 128,
                "temperature": 0,
            },
        }

    try:
        async with client.stream(
            "POST", url, json=payload
        ) as response:
            response.raise_for_status()
            event = None

            async for line in response.aiter_lines():
                if not line:
                    continue

                if mode == "gateway":
                    if line.startswith("event:"):
                        event = line[6:].strip()
                        continue

                    if not line.startswith("data:"):
                        continue

                    data = json.loads(line[5:])

                    if event == "error":
                        raise ValueError(str(data))

                    if data.get("simulated") is not False:
                        raise ValueError("Unexpected simulated response")

                    text = data.get("text", "")
                    done = event == "done"
                else:
                    data = json.loads(line)

                    if "error" in data:
                        raise ValueError(str(data))

                    text = data.get("response", "")
                    done = data.get("done") is True

                if text:
                    now = perf_counter()
                    if first is None:
                        first = now
                    last = now
                    output.append(text)

                if done:
                    if data.get("model") != MODEL:
                        raise ValueError("Unexpected model")

                    tokens = data.get(
                        "completion_tokens"
                        if mode == "gateway"
                        else "eval_count"
                    )
                    queue_ms = data.get("queue_ms")
                    completed = True
                    break

        if not completed or first is None:
            raise ValueError("Incomplete or empty stream")

        if not "".join(output).strip():
            raise ValueError("Empty generation")

        end = perf_counter()

        return {
            "index": index,
            "ok": True,
            "ttft_ms": (first - start) * 1000,
            "latency_ms": (end - start) * 1000,
            "estimated_tpot_ms": (
                (last - first) * 1000 / (tokens - 1)
                if type(tokens) is int and tokens > 1
                else None
            ),
            "completion_tokens": tokens,
            "queue_ms": queue_ms,
        }

    except (httpx.HTTPError, ValueError) as exc:
        return {
            "index": index,
            "ok": False,
            "error": str(exc),
            "latency_ms": (perf_counter() - start) * 1000,
        }


def percentile(values, p):
    values = sorted(values)
    return values[math.ceil(len(values) * p) - 1] if values else None


async def run_level(client, mode, count, concurrency):
    indices = iter(range(1, count + 1))

    async def worker():
        return [
            await request(client, mode, i)
            for i in indices
        ]

    start = perf_counter()
    groups = await asyncio.gather(
        *(worker() for _ in range(min(count, concurrency)))
    )
    elapsed = perf_counter() - start

    samples = [s for group in groups for s in group]
    good = [s for s in samples if s["ok"]]

    ttft = [s["ttft_ms"] for s in good]
    latency = [s["latency_ms"] for s in good]
    queue = [
        s["queue_ms"] for s in good
        if s["queue_ms"] is not None
    ]
    tpot = [
        s["estimated_tpot_ms"] for s in good
        if s["estimated_tpot_ms"] is not None
    ]

    counts = [s["completion_tokens"] for s in good]
    tokens = (
        sum(counts)
        if counts and all(type(n) is int for n in counts)
        else None
    )

    return {
        "mode": mode,
        "concurrency": concurrency,
        "requests": count,
        "successful": len(good),
        "failed": count - len(good),
        "elapsed_seconds": elapsed,
        "ttft_p50_ms": median(ttft) if ttft else None,
        "ttft_p95_ms": percentile(ttft, 0.95),
        "latency_p50_ms": median(latency) if latency else None,
        "latency_p95_ms": percentile(latency, 0.95),
        "mean_queue_ms": mean(queue) if queue else None,
        "estimated_tpot_p50_ms": median(tpot) if tpot else None,
        "requests_per_second": len(good) / elapsed,
        "completion_tokens": tokens,
        "tokens_per_second": (
            tokens / elapsed if tokens is not None else None
        ),
        "samples": samples,
    }


async def main(args):
    async with httpx.AsyncClient(
        timeout=120, trust_env=False
    ) as client:
        health = await client.get(GATEWAY + "/health")
        health.raise_for_status()
        assert health.json()["mode"] == "ollama"

        metrics = await client.get(GATEWAY + "/metrics")
        metrics.raise_for_status()
        config = metrics.json()["config"]

        assert config["providers"][0]["name"] == "ollama:" + MODEL
        assert config["providers"][0]["max_tokens"] == 128

        for mode in ("direct", "gateway"):
            warmup = await request(client, mode, 0)
            if not warmup["ok"]:
                raise RuntimeError(warmup)

        results = []

        for i, concurrency in enumerate(args.concurrency):
            modes = (
                ("direct", "gateway")
                if i % 2 == 0
                else ("gateway", "direct")
            )

            for mode in modes:
                result = await run_level(
                    client, mode, args.requests, concurrency
                )
                results.append(result)

                print(
                    mode,
                    "clients:", concurrency,
                    "OK:", result["successful"],
                    "/", args.requests,
                    "TTFT P50:", result["ttft_p50_ms"],
                    "Latency P95:", result["latency_p95_ms"],
                    "Tokens/s:", result["tokens_per_second"],
                    flush=True,
                )

        report = {
            "model": MODEL,
            "platform": platform.platform(),
            "gateway_config": config,
            "results": results,
        }

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print("Report:", args.out)

        return int(any(r["failed"] for r in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument(
        "--concurrency", type=int, nargs="+", default=[1, 2, 4]
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("llm_gateway/benchmark-output/stream-v2.json"),
    )
    args = parser.parse_args()
    if args.requests < 1 or min(args.concurrency) < 1:
        parser.error("requests and concurrency must be positive")
    raise SystemExit(asyncio.run(main(args)))
