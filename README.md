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

Install and start Ollama separately. The default model is `qwen3:8b`; use an installed model (see `ollama list`). The gateway uses Ollama's streaming and non-streaming [generate endpoint](https://docs.ollama.com/api/generate).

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
| GATEWAY_REQUEST_TIMEOUT | unset | optional total queue and generation budget in seconds |
| GATEWAY_CIRCUIT_FAILURE_THRESHOLD | 0 | transient failures before a provider circuit opens; 0 disables it |
| GATEWAY_CIRCUIT_RECOVERY_SECONDS | 30 | cooldown before one recovery probe is allowed |

### One deadline across providers

For example, start the gateway with `GATEWAY_REQUEST_TIMEOUT=20` to give
each request a single 20-second budget. Time in the queue, primary and
fallback calls, and successive stream reads all consume the same budget.
A fallback only gets the remaining time. A shorter queue timeout still
returns 429. A shorter attempt timeout can still trigger fallback before
the first token.

On budget expiry, `/generate` returns HTTP 504. An open stream sends a
terminal `error` event with code 504. Both increment `deadline_exceeded`
in `/metrics`. The timer never interrupts an SSE write. The gateway checks
elapsed time again on the next read. Cancellation and provider cleanup
can extend the observed response time.

Connection failures, timeout, a missing model, 429 and server errors allow fallback. Other HTTP request errors return 502. When providers are exhausted before the request deadline, return 503. When admission is full or the queue wait expires, return 429. Ollama mode never substitutes a mock response.

## Provider circuit breaker

Set `GATEWAY_CIRCUIT_FAILURE_THRESHOLD` to a positive integer to isolate a
provider after that many transient failures or attempt timeouts. The default
of `0` preserves the original fallback behavior. An open provider is skipped
during its cooldown, so healthy providers do not wait on a repeatedly failing
one. After `GATEWAY_CIRCUIT_RECOVERY_SECONDS`, exactly one concurrent request
is admitted as a half-open probe. A successful probe closes the circuit. A
transient probe failure starts the cooldown again.

Provider rejections and client cancellation do not open the circuit. A stream
that has already emitted text still terminates with an interruption error
instead of retrying another provider, which prevents duplicate output. The
breaker is process-local and is intentionally not a distributed health
coordinator.

For a deterministic offline run:

```sh
GATEWAY_CIRCUIT_FAILURE_THRESHOLD=3 \
GATEWAY_CIRCUIT_RECOVERY_SECONDS=10 \
python -m unittest discover -s llm_gateway/tests -v
```

The tests use a fake clock and controlled providers. They verify threshold
opening, cooldown skipping, one-probe recovery under concurrent requests, and
no fallback after partial stream output.
 
## Inspect successful request latency

Run `python -m unittest discover -s llm_gateway/tests -p test_metrics.py -v`
to exercise bucket boundaries, provider fallback, interrupted streams and
an empty completion offline. With the service running, inspect
`curl -s http://127.0.0.1:8000/metrics | python -m json.tool`.

Under `success_latency`, `generate` and `stream` separate queue wait
(`queue_ms`) from total gateway time (`latency_ms`, including queueing).
Stream `ttft_ms` measures time from request handling to the first nonempty
text chunk. Only a completed stream with text contributes a TTFT sample.
A fallback contributes one completion. Inspect failure counters alongside
these distributions because slow timeouts are excluded.

Each metric has 15 inclusive upper bounds in milliseconds plus an overflow
counter. `cumulative` reports counts at or below each bound. The p50 and p95
fields give the first bound covering the nearest rank, rounded up.
A null bound means no samples or a percentile beyond 120,000 ms. Inspect
`count` and `overflow` to distinguish them. Each observation updates one
counter. Snapshots accumulate counters on read. Counts reset with the app
and retain no request text or individual samples.

## Benchmark

Leave the server running. From the repository root in the virtual environment:

```sh
python -m llm_gateway.benchmark --requests 8 --concurrency 1 2 4
```

The client warms up once, then submits eight requests at each concurrency level with one outstanding request per client. The prompt asks for a short sentence. The JSON report under `llm_gateway/benchmark-output/` includes each sample, success and failure counts, client-observed p50 and p95 latency for successful requests, mean gateway queue wait, successful requests per second and completion tokens per second when all successful responses report token counts. Warmup is excluded. Tokens per second use total measured wall time and are distinct from the model's internal decode speed. This measures the gateway plus backend, without a direct-to-Ollama baseline.

For offline experiments, start the service with `GATEWAY_MODE=mock` and add `--allow-mock` to the benchmark command. The benchmark checks the service mode and each successful response's simulation flag. Errors affect success counts and exit status. Mock runs are not real model inference measurements.

## Scope

This is a single-process, localhost-only prototype. Admission bounds gateway requests, while the model server controls its own scheduling. An HTTP timeout may not immediately cancel upstream inference. There is no shared rate limiting, persistent metrics, authentication, batching or cache. The optional fallback shares the same Ollama server and cannot recover a server-wide outage. CI tests use mocked upstream HTTP responses and controlled asynchronous providers. Real model performance requires a separate local run.

## Streaming

POST /generate/stream returns Server-Sent Events (SSE).

- Incremental text delivery through token events.
- Completion metadata, TTFT, queue wait and latency.
- Application-level error events.
- Fallback before output, but not after partial output.
- Shared bounded admission control.

A local HTTP disconnect experiment verified slot release
and successful recovery with a subsequent real model request.

## Streaming benchmark

Run with Qwen3 8B and GATEWAY_CONCURRENCY=1.

    python -m llm_gateway.benchmark_stream --requests 8 --concurrency 1 2 4

| Clients | Direct TTFT p50 | Gateway TTFT p50 | Direct latency p95 | Gateway latency p95 |
|---|---:|---:|---:|---:|
| 1 | 55.00 ms | 66.04 ms | 591.18 ms | 512.78 ms |
| 2 | 412.93 ms | 457.82 ms | 859.10 ms | 946.90 ms |
| 4 | 1036.76 ms | 1079.56 ms | 1559.83 ms | 1520.48 ms |

Results on macOS arm64:

- 48/48 streaming comparison requests succeeded.
- 24/24 non-streaming requests succeeded.
- 28 automated tests passed.
- Single-client median TTFT difference: approximately 11 ms.
- Four-client throughput: 22.74 direct vs 22.44 gateway tokens/s.

These are small local experiments, not production load tests
or isolated measurements of gateway overhead.

Raw benchmark results:

- [Streaming](llm_gateway/benchmarks/results/qwen3-8b-stream-v2-mac.json)
- [Non-streaming](llm_gateway/benchmarks/results/qwen3-8b-nonstream-v2-mac.json)
