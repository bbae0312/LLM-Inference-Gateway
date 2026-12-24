# LLM Inference Gateway

An experimental FastAPI service for local LLM inference. It routes requests to a local Ollama model, limits active generations and measures performance under concurrent HTTP requests. Mock providers remain available for offline tests.

## Architecture

`HTTP request → bounded admission queue → provider routing → Ollama → response and metrics`

The gateway limits active requests and queue size, applies per-attempt deadlines, and optionally retries through a fallback model.

## Setup

From the repository root, with Python 3.11+:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r llm_gateway/requirements.txt
python -m unittest discover -s llm_gateway/tests -v
```

## Run a local model

Install and start Ollama separately. The default model is `qwen3:8b`; use an installed model (see `ollama list`). The gateway uses Ollama's non-streaming [generate endpoint](https://docs.ollama.com/api/generate).

```sh
GATEWAY_MODE=ollama OLLAMA_MODEL=qwen3:8b python -m uvicorn llm_gateway.app:app --host 127.0.0.1 --port 8000
```

From another terminal:

```sh
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/generate -H 'Content-Type: application/json' -d '{"prompt":"Explain a queue in one sentence."}'
curl -s http://127.0.0.1:8000/metrics
```

A real response has `simulated: false`, the provider name, model, available token counts, gateway latency and time waiting for admission. Health indicates the service is running; only generation verifies the model is available. Metrics are cumulative and reset when the process restarts.

| Environment variable | Default | Purpose |
|---|---|---|
| GATEWAY_MODE | mock | mock or ollama |
| OLLAMA_MODEL | qwen3:8b | primary installed Ollama model |
| OLLAMA_FALLBACK_MODEL | unset | optional distinct installed model |
| GATEWAY_MAX_TOKENS | 128 | max generated tokens per attempt |
| GATEWAY_ATTEMPT_TIMEOUT | 60 | per-attempt deadline in seconds (mock uses 0.5) |
| GATEWAY_CONCURRENCY | 2 | maximum active requests per process |
| GATEWAY_QUEUE_SIZE | 8 | maximum waiting requests |
| GATEWAY_QUEUE_TIMEOUT | 15 | queue wait limit in seconds |

Connection failures, timeout, a missing model, 429 and server errors allow fallback. Other HTTP request errors return 502. When no provider succeeds, return 503. When admission is full or the queue wait expires, return 429. Ollama mode never substitutes a mock response.

## Benchmark

Leave the server running. From the repository root in the virtual environment:

```sh
python -m llm_gateway.benchmark --requests 8 --concurrency 1 2 4
```

The client warms up once, then submits eight requests at each concurrency level with one outstanding request per client. The prompt asks for a short sentence. The JSON report under `llm_gateway/benchmark-output/` includes each sample, success and failure counts, client-observed p50 and p95 latency for successful requests, mean gateway queue wait, successful requests per second and completion tokens per second when all successful responses report token counts. Warmup is excluded. Tokens per second use total measured wall time and are distinct from the model's internal decode speed. This measures the gateway plus backend, without a direct-to-Ollama baseline.

For offline experiments, start the service with `GATEWAY_MODE=mock` and add `--allow-mock` to the benchmark command. The benchmark checks the service mode and each successful response's simulation flag. Errors affect success counts and exit status. Mock runs are not real model inference measurements.

## Scope

This is a single-process, localhost-only prototype. Admission bounds gateway requests, while the model server controls its own scheduling. An HTTP timeout may not immediately cancel upstream inference. There is no shared rate limiting, persistent metrics, authentication, streaming, batching or cache. The optional fallback shares the same Ollama server and cannot recover a server-wide outage. CI tests use mocked upstream HTTP responses and controlled asynchronous providers. Real model performance requires a separate local run.
