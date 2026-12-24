import unittest

from llm_gateway.benchmark import summarize


class BenchmarkTests(unittest.TestCase):
    def test_goodput_excludes_failed_requests(self):
        samples = [
            {"status": 200, "latency_ms": 50, "completion_tokens": 10, "queue_ms": 3, "provider": "p"},
            {"status": 200, "latency_ms": 90, "completion_tokens": 20, "queue_ms": 5, "provider": "p"},
            {"status": 429, "latency_ms": 1},
        ]
        result = summarize(samples, 2)
        self.assertEqual(result["successful_requests_per_second"], 1)
        self.assertEqual(result["p50_ms"], 70)
        self.assertEqual(result["p95_ms"], 90)
        self.assertEqual(result["completion_tokens_per_second"], 15)
        self.assertEqual(result["failed"], 1)

    def test_missing_token_count_is_unknown(self):
        result = summarize([{"status": 200, "latency_ms": 1, "completion_tokens": None,
                             "queue_ms": 0, "provider": "p"}], 1)
        self.assertIsNone(result["completion_tokens_per_second"])

    def test_no_successful_requests(self):
        result = summarize([{"status": "transport_error", "latency_ms": 1}], 1)
        self.assertEqual(result["successful_requests_per_second"], 0)
        self.assertIsNone(result["p95_ms"])


if __name__ == "__main__":
    unittest.main()
