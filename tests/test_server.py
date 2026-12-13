import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from backend.server import Handler


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_health(self):
        data = json.load(urlopen(self.url + "/api/health"))
        self.assertEqual(data["status"], "ok")
        self.assertIn("environment", data)

    def test_frontend(self):
        with urlopen(self.url + "/") as r:
            self.assertIn(b"KernelForge", r.read())
            self.assertEqual(r.status, 200)

    def test_invalid_config(self):
        req = Request(
            self.url + "/api/run",
            json.dumps({"preset": "malicious"}).encode(),
            {"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as error:
            urlopen(req)
        self.assertEqual(error.exception.code, 400)

    def test_optimization_and_evaluation_endpoints_and_bounds(self):
        data = json.load(urlopen(self.url + "/api/optimizations"))
        self.assertIn("runs", data)
        evals = json.load(urlopen(self.url + "/api/evaluations"))
        self.assertIn("runs", evals)
        for bad in (
            {"size": 512, "budget": 999},
            {"size": 512, "family": "untrusted"},
            {"size": 512, "policy": "arbitrary"},
            {"size": 512, "dist": "invalid"},
        ):
            req = Request(
                self.url + "/api/optimize",
                json.dumps(bad).encode(),
                {"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as error:
                urlopen(req)
            self.assertEqual(error.exception.code, 400)

    def test_no_path_traversal(self):
        with self.assertRaises(HTTPError):
            urlopen(self.url + "/badfile.txt")


if __name__ == "__main__":
    unittest.main()
