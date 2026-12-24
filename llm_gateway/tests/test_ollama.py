import json
import os
import unittest
from unittest.mock import patch

import httpx

from llm_gateway.app import configured_router, create_app
from llm_gateway.ollama import OllamaProvider
from llm_gateway.router import Router


class OllamaTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_adapter_response(self):
        def handler(request):
            self.assertEqual(request.url.path, "/api/generate")
            body = json.loads(request.content)
            self.assertEqual(body["model"], "qwen3:8b")
            self.assertEqual(body["prompt"], "hello")
            self.assertFalse(body["stream"])
            self.assertFalse(body["think"])
            return httpx.Response(200, json={"done": True, "response": "Hello!",
                                             "prompt_eval_count": 5, "eval_count": 3})

        provider = OllamaProvider("qwen3:8b", transport=httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(Router((provider,)))),
                                     base_url="http://gateway") as client:
            response = await client.post("/generate", json={"prompt": "hello"})
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertFalse(body["simulated"])
            self.assertEqual(body["provider"], "ollama:qwen3:8b")
            self.assertEqual(body["completion_tokens"], 3)
            self.assertEqual(body["prompt_tokens"], 5)
            self.assertGreaterEqual(body["latency_ms"], body["queue_ms"])
            metrics = (await client.get("/metrics")).json()
            self.assertEqual(metrics["providers"], {"ollama:qwen3:8b": 1})

    async def test_fallback_on_missing_model(self):
        calls = []

        def handler(request):
            model = json.loads(request.content)["model"]
            calls.append(model)
            if model == "missing":
                return httpx.Response(404)
            return httpx.Response(200, json={"done": True, "response": "OK"})

        transport = httpx.MockTransport(handler)
        router = Router((OllamaProvider("missing", transport=transport),
                         OllamaProvider("backup", transport=transport)))
        result = await router.generate("hello")
        self.assertEqual(calls, ["missing", "backup"])
        self.assertEqual(result.model, "backup")
        self.assertFalse(result.simulated)

    async def test_connection_failure_is_not_mock_success(self):
        def handler(request):
            raise httpx.ConnectError("unavailable", request=request)

        provider = OllamaProvider("primary", transport=httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(Router((provider,)))),
                                     base_url="http://gateway") as client:
            response = await client.post("/generate", json={"prompt": "hello"})
            self.assertEqual(response.status_code, 503)

    async def test_rejected_request_does_not_fall_back(self):
        calls = []

        def handler(request):
            calls.append(json.loads(request.content)["model"])
            return httpx.Response(400)

        transport = httpx.MockTransport(handler)
        router = Router((OllamaProvider("primary", transport=transport),
                         OllamaProvider("backup", transport=transport)))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(router)),
                                     base_url="http://gateway") as client:
            response = await client.post("/generate", json={"prompt": "hello"})
            self.assertEqual(response.status_code, 502)
            self.assertEqual(calls, ["primary"])

    async def test_invalid_or_incomplete_response(self):
        for payload in ([], {"done": False, "response": "partial"}, {"done": True, "response": ""}):
            with self.subTest(payload=payload):
                provider = OllamaProvider(
                    "primary", transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
                )
                async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=create_app(Router((provider,)))),
                        base_url="http://gateway") as client:
                    response = await client.post("/generate", json={"prompt": "hello"})
                    self.assertEqual(response.status_code, 503)

    def test_real_mode_does_not_install_mock_fallback(self):
        with patch.dict(os.environ, {"GATEWAY_MODE": "ollama", "OLLAMA_MODEL": "qwen3:8b",
                                    "OLLAMA_FALLBACK_MODEL": ""}):
            router, mode = configured_router()
        self.assertEqual(mode, "ollama")
        self.assertEqual([p.name for p in router.providers], ["ollama:qwen3:8b"])
        self.assertTrue(all(isinstance(p, OllamaProvider) for p in router.providers))


if __name__ == "__main__":
    unittest.main()
