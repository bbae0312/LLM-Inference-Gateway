"""A local inference API with explicit mock and Ollama modes."""
import os
from collections import Counter
from time import perf_counter

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .limits import Admission, Overloaded
from .ollama import OllamaProvider
from .router import AllProvidersUnavailable, MockProvider, ProviderRejected, Router


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4096)


class GenerateResponse(BaseModel):
    text: str
    provider: str
    simulated: bool
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float
    queue_ms: float


def configured_router():
    mode = os.getenv("GATEWAY_MODE", "mock")
    if mode == "mock":
        return Router((MockProvider("primary"), MockProvider("backup"))), mode
    if mode != "ollama":
        raise ValueError("GATEWAY_MODE must be mock or ollama")
    primary = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    fallback = os.getenv("OLLAMA_FALLBACK_MODEL")
    models = [primary]
    if fallback and fallback != primary:
        models.append(fallback)
    providers = tuple(OllamaProvider(model, max_tokens=int(os.getenv("GATEWAY_MAX_TOKENS", "128")))
                      for model in models)
    return Router(providers, attempt_timeout=float(os.getenv("GATEWAY_ATTEMPT_TIMEOUT", "60"))), mode


def create_app(router: Router | None = None, *, concurrency=2, queue_size=8,
               queue_timeout=15.0) -> FastAPI:
    mode = "custom"
    if router is None:
        router, mode = configured_router()
    admission = Admission(concurrency, queue_size, queue_timeout)
    outcomes = Counter()
    providers = Counter()
    app = FastAPI(title="LLM Gateway (local experiment)")

    @app.get("/health")
    async def health():
        return {"status": "ok", "mode": mode}

    @app.get("/metrics")
    async def metrics():
        return {
            "requests": outcomes["received"],
            "succeeded": outcomes["succeeded"],
            "overloaded": outcomes["overloaded"],
            "unavailable": outcomes["unavailable"],
            "rejected": outcomes["rejected"],
            "active": admission.active,
            "waiting": admission.waiting,
            "providers": dict(providers),
            "config": {"concurrency": concurrency, "queue_size": queue_size,
                       "queue_timeout_seconds": queue_timeout,
                       "attempt_timeout_seconds": router.attempt_timeout,
                       "providers": [{"name": provider.name,
                                      "max_tokens": getattr(provider, "max_tokens", None)}
                                     for provider in router.providers]},
        }

    @app.post("/generate", response_model=GenerateResponse)
    async def generate(request: GenerateRequest):
        outcomes["received"] += 1
        start = perf_counter()
        try:
            async with admission.acquire() as wait_ms:
                result = await router.generate(request.prompt)
        except Overloaded:
            outcomes["overloaded"] += 1
            raise HTTPException(429, "Gateway at capacity") from None
        except AllProvidersUnavailable:
            outcomes["unavailable"] += 1
            raise HTTPException(503, "No provider available") from None
        except ProviderRejected:
            outcomes["rejected"] += 1
            raise HTTPException(502, "Provider rejected request") from None
        outcomes["succeeded"] += 1
        providers[result.provider] += 1
        return GenerateResponse(
            text=result.text, provider=result.provider, simulated=result.simulated,
            model=result.model, prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens, queue_ms=wait_ms,
            latency_ms=(perf_counter() - start) * 1000,
        )

    return app


app = create_app(concurrency=int(os.getenv("GATEWAY_CONCURRENCY", "2")),
                 queue_size=int(os.getenv("GATEWAY_QUEUE_SIZE", "8")),
                 queue_timeout=float(os.getenv("GATEWAY_QUEUE_TIMEOUT", "15")))
