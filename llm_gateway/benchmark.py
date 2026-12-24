"""Measure HTTP generation latency and throughput at different concurrency levels."""
import argparse
import asyncio
import json
import math
import platform
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import httpx


def summarize(samples, elapsed):
    successful = [sample for sample in samples if sample["status"] == 200]
    latencies = sorted(sample["latency_ms"] for sample in successful)
    tokens = [sample["completion_tokens"] for sample in successful]
    all_counted = bool(tokens) and all(value is not None for value in tokens)
    return {
        "requests": len(samples),
        "successful": len(successful),
        "failed": len(samples) - len(successful),
        "status_counts": dict(Counter(str(s["status"]) for s in samples)),
        "elapsed_seconds": elapsed,
        "successful_requests_per_second": len(successful) / elapsed,
        "p50_ms": median(latencies) if latencies else None,
        "p95_ms": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None,
        "mean_queue_ms": sum(s["queue_ms"] for s in successful) / len(successful) if successful else None,
        "completion_tokens": sum(tokens) if all_counted else None,
        "completion_tokens_per_second": sum(tokens) / elapsed if all_counted else None,
        "providers": dict(Counter(s["provider"] for s in successful)),
    }


async def request(client, url, index, allow_mock):
    start = perf_counter()
    try:
        response = await client.post(url + "/generate", json={
            "prompt": f"Give one short English sentence using the number {index}."
        })
    except httpx.RequestError as exc:
        return {"status": "transport_error", "error": type(exc).__name__,
                "latency_ms": (perf_counter() - start) * 1000}
    sample = {"status": response.status_code, "latency_ms": (perf_counter() - start) * 1000}
    if response.status_code != 200:
        return sample

    data = response.json()
    if data.get("simulated") is not allow_mock:
        raise ValueError("unexpected provider mode; use --allow-mock only for simulated runs")
    if not isinstance(data.get("text"), str) or not data["text"].strip():
        raise ValueError("empty generation")
    sample.update(provider=data["provider"], model=data["model"],
                  completion_tokens=data["completion_tokens"], queue_ms=data["queue_ms"])
    return sample


async def benchmark(url, requests, levels, timeout, allow_mock):
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        health = await client.get(url + "/health")
        health.raise_for_status()
        mode = health.json()["mode"]
        expected = "mock" if allow_mock else "ollama"
        if mode != expected:
            raise ValueError(f"expected gateway mode {expected}, got {mode}")
        settings = await client.get(url + "/metrics")
        settings.raise_for_status()
        warmup = await request(client, url, 0, allow_mock)
        if warmup["status"] != 200:
            raise ValueError(f"warmup failed: {warmup['status']}")
        results = []
        print("Clients  OK/Total    Requests/s    P50 ms    P95 ms    Tokens/s")
        for concurrency in levels:
            indices = iter(range(1, requests + 1))

            async def worker():
                return [await request(client, url, i, allow_mock) for i in indices]

            start = perf_counter()
            groups = await asyncio.gather(*(worker() for _ in range(min(requests, concurrency))))
            elapsed = perf_counter() - start
            samples = [sample for group in groups for sample in group]
            result = {"concurrency": concurrency, **summarize(samples, elapsed), "samples": samples}
            results.append(result)

            def fmt(value):
                return f"{value:.2f}" if value is not None else "-"

            print(f"{concurrency:7}  {result['successful']:2}/{requests:<5}  "
                  f"{result['successful_requests_per_second']:10.2f}  "
                  f"{fmt(result['p50_ms']):>8}  {fmt(result['p95_ms']):>8}  "
                  f"{fmt(result['completion_tokens_per_second']):>10}", flush=True)
        return {"mode": mode, "platform": platform.platform(),
                "gateway_config": settings.json()["config"], "warmup": warmup,
                "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=8, help="requests per concurrency level")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--allow-mock", action="store_true", help="benchmark simulated responses only")
    parser.add_argument("--out", type=Path, default=Path("llm_gateway/benchmark-output/run.json"))
    args = parser.parse_args()
    if args.requests < 1 or min(args.concurrency) < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("requests, concurrency and timeout must be positive")
    data = asyncio.run(benchmark(args.url.rstrip("/"), args.requests, args.concurrency,
                                 args.timeout, args.allow_mock))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {args.out}")
    return int(any(result["failed"] for result in data["results"]))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, httpx.HTTPError) as error:
        raise SystemExit(f"benchmark: {error}")
