import unittest

from fastapi.testclient import TestClient

from llm_gateway.app import create_app
from llm_gateway.router import MockProvider, Router


class GatewayTests(unittest.TestCase):
    def client(self, primary, backup):
        return TestClient(create_app(Router((primary, backup), attempt_timeout=0.02)))

    def test_primary_serves_request(self):
        with self.client(MockProvider("primary"), MockProvider("backup")) as client:
            response = client.post("/generate", json={"prompt": "hello"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["provider"], "primary")
            self.assertTrue(response.json()["simulated"])

    def test_transient_failure_falls_back(self):
        with self.client(MockProvider("primary", unavailable=True), MockProvider("backup")) as client:
            response = client.post("/generate", json={"prompt": "hello"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["provider"], "backup")

    def test_timeout_falls_back(self):
        with self.client(MockProvider("primary", delay=0.2), MockProvider("backup")) as client:
            response = client.post("/generate", json={"prompt": "hello"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["provider"], "backup")

    def test_all_unavailable(self):
        with self.client(MockProvider("primary", unavailable=True),
                         MockProvider("backup", unavailable=True)) as client:
            response = client.post("/generate", json={"prompt": "hello"})
            self.assertEqual(response.status_code, 503)

    def test_invalid_prompt(self):
        with self.client(MockProvider("primary"), MockProvider("backup")) as client:
            response = client.post("/generate", json={"prompt": ""})
            self.assertEqual(response.status_code, 422)

    def test_health(self):
        with TestClient(create_app()) as client:
            self.assertEqual(client.get("/health").json(), {"status": "ok", "mode": "mock"})


if __name__ == "__main__":
    unittest.main()
