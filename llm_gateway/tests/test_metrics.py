import json
import unittest

from fastapi.testclient import TestClient

from llm_gateway.app import create_app
from llm_gateway.metrics import LatencyHistogram
from llm_gateway.router import MockProvider, ProviderUnavailable, Router, StreamChunk


class HistogramTests(unittest.TestCase):
    def test_empty_and_overflow_are_explicit(self):
        hist = LatencyHistogram()
        self.assertIsNone(hist.snapshot()["p50_upper_ms"])
        hist.observe(120000)
        hist.observe(120001)
        snap = hist.snapshot()
        self.assertEqual(snap["count"], 2)
        self.assertEqual(snap["p50_upper_ms"], 120000)
        self.assertIsNone(snap["p95_upper_ms"])
        self.assertEqual(snap["overflow"], 1)

    def test_nearest_rank_and_inclusive_buckets(self):
        hist = LatencyHistogram()
        for value in [0] * 9 + [1] + [1.01] * 8 + [10, 11]:
            hist.observe(value)
        snap = hist.snapshot()
        self.assertEqual(snap["p50_upper_ms"], 1)
        self.assertEqual(snap["p95_upper_ms"], 10)
        self.assertEqual([b["count"] for b in snap["cumulative"][:4]], [10, 18, 19, 20])
        hist.observe(11)
        self.assertEqual(hist.snapshot()["p95_upper_ms"], 25)


class StreamFixture(MockProvider):
    async def stream(self, prompt):
        if prompt == "interrupt":
            yield StreamChunk(text="partial", provider=self.name, simulated=True)
            raise ProviderUnavailable()
        yield StreamChunk(text="", provider=self.name, simulated=True, done=True)


class MetricsTests(unittest.TestCase):
    def test_fallback_counts_once_per_route_and_matches_response(self):
        router = Router((MockProvider("busy", unavailable=True), MockProvider("backup")))
        with TestClient(create_app(router)) as client:
            regular = client.post("/generate", json={"prompt": "test"}).json()
            stream = client.post("/generate/stream", json={"prompt": "test"}).text
            done = json.loads(stream.split("event: done\ndata: ")[1])
            metrics = client.get("/metrics").json()
            self.assertEqual(metrics["providers"], {"backup": 2})
            for route, payload in (("generate", regular), ("stream", done)):
                for key, hist in metrics["success_latency"][route].items():
                    self.assertEqual(hist["count"], 1)
                    for bucket in hist["cumulative"]:
                        self.assertEqual(bucket["count"], int(payload[key] <= bucket["le_ms"]))
        with TestClient(create_app(router)) as other:
            groups = other.get("/metrics").json()["success_latency"]
            self.assertTrue(all(h["count"] == 0 for g in groups.values() for h in g.values()))

    def test_partial_failures_excluded_and_empty_stream_has_no_first_token(self):
        with TestClient(create_app(Router((StreamFixture("test", unavailable=True),)))) as client:
            self.assertEqual(client.post("/generate", json={"prompt": "fail"}).status_code, 503)
            partial = client.post("/generate/stream", json={"prompt": "interrupt"})
            self.assertIn("event: error", partial.text)
            client.post("/generate/stream", json={"prompt": "empty"})
            metrics = client.get("/metrics").json()
            self.assertEqual(metrics["unavailable"], 2)
            groups = metrics["success_latency"]
            self.assertEqual(groups["generate"]["latency_ms"]["count"], 0)
            self.assertEqual(groups["stream"]["queue_ms"]["count"], 1)
            self.assertEqual(groups["stream"]["latency_ms"]["count"], 1)
            self.assertEqual(groups["stream"]["ttft_ms"]["count"], 0)
