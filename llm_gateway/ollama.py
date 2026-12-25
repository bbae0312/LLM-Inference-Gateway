"""Adapter for Ollama's non-streaming generate endpoint."""
import json
from dataclasses import dataclass

import httpx

from .router import ProviderRejected, ProviderResult, ProviderUnavailable, StreamChunk


def token_count(value):
    if type(value) is int and value >= 0:
        return value
    return None


@dataclass
class OllamaProvider:
    model: str
    base_url: str = "http://127.0.0.1:11434"
    max_tokens: int = 128
    transport: httpx.AsyncBaseTransport | None = None

    def __post_init__(self):
        if not self.model.strip() or self.max_tokens < 1:
            raise ValueError("a model and positive token limit are required")

    @property
    def name(self):
        return f"ollama:{self.model}"

    async def generate(self, prompt: str) -> ProviderResult:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"num_predict": self.max_tokens, "temperature": 0},
        }
        try:
            # The router owns the end-to-end attempt timeout.
            async with httpx.AsyncClient(timeout=None, trust_env=False,
                                         transport=self.transport) as client:
                response = await client.post(
                    self.base_url.rstrip("/") + "/api/generate", json=payload
                )
        except httpx.RequestError as exc:
            raise ProviderUnavailable(self.name) from exc

        if response.status_code in (404, 408, 429) or response.status_code >= 500:
            raise ProviderUnavailable(self.name)
        if not response.is_success:
            raise ProviderRejected(self.name)

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderUnavailable(self.name) from exc
        if (not isinstance(data, dict) or data.get("done") is not True
                or not isinstance(data.get("response"), str)
                or not data["response"].strip()):
            raise ProviderUnavailable(self.name)

        return ProviderResult(
            text=data["response"], provider=self.name, simulated=False, model=self.model,
            prompt_tokens=token_count(data.get("prompt_eval_count")),
            completion_tokens=token_count(data.get("eval_count")),
        )


    async def stream(self, prompt: str):
        # Yield incremental responses from Ollama.
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,
            "think": False,
            "options": {
                "num_predict": self.max_tokens,
                "temperature": 0,
            },
        }

        try:
            async with httpx.AsyncClient(
                timeout=None,
                trust_env=False,
                transport=self.transport,
            ) as client:
                async with client.stream(
                    "POST",
                    self.base_url.rstrip("/") + "/api/generate",
                    json=payload,
                ) as response:
                    if response.status_code in (404, 408, 429) or response.status_code >= 500:
                        raise ProviderUnavailable(self.name)

                    if not response.is_success:
                        raise ProviderRejected(self.name)

                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue

                        data = json.loads(line)

                        if (
                            not isinstance(data, dict)
                            or "error" in data
                            or not isinstance(data.get("response"), str)
                            or type(data.get("done")) is not bool
                        ):
                            raise ProviderUnavailable(self.name)

                        yield StreamChunk(
                            text=data["response"],
                            provider=self.name,
                            simulated=False,
                            done=data["done"],
                            model=self.model,
                            prompt_tokens=token_count(
                                data.get("prompt_eval_count")
                            ),
                            completion_tokens=token_count(
                                data.get("eval_count")
                            ),
                        )

                        if data["done"]:
                            return

        except (httpx.RequestError, ValueError) as exc:
            raise ProviderUnavailable(self.name) from exc

        raise ProviderUnavailable("Incomplete upstream stream")
