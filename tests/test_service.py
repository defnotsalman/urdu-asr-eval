import json
import threading
import unittest
import urllib.error
import urllib.request

from urdu_asr_eval.service import (
    ValidationError,
    evaluate_payload,
    health_payload,
    make_stdlib_server,
)

try:
    import fastapi  # noqa: F401
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


class TestEvaluatePayload(unittest.TestCase):
    def test_health(self):
        self.assertEqual(health_payload()["status"], "ok")

    def test_single_pair(self):
        out = evaluate_payload({"reference": "mera naam salman hai",
                                "hypothesis": "mera naam salmaan hai"})
        self.assertEqual(out["utterances"], 1)
        self.assertEqual(out["per_utterance"][0]["substitutions"], 1)
        self.assertEqual(out["corpus_wer"], 0.25)

    def test_batch_corpus_wer_is_word_weighted(self):
        out = evaluate_payload({"pairs": [
            {"reference": "a b", "hypothesis": "a c"},          # 1/2
            {"reference": "a b c d e f g h", "hypothesis": "a b c d e f g h"},
        ]})
        self.assertEqual(out["utterances"], 2)
        self.assertEqual(out["corpus_wer"], 0.1)   # 1 error / 10 words
        self.assertEqual(out["mean_wer"], 0.25)    # unweighted mean differs

    def test_align_option(self):
        out = evaluate_payload({"reference": "a b", "hypothesis": "a x b",
                                "align": True})
        entry = out["per_utterance"][0]
        self.assertIn("alignment_view", entry)
        self.assertEqual([op["kind"] for op in entry["alignment"]],
                         ["match", "insertion", "match"])

    def test_roman_variants_option(self):
        payload = {"reference": "bohat acha", "hypothesis": "boht achha"}
        self.assertGreater(evaluate_payload(payload)["corpus_wer"], 0)
        self.assertEqual(
            evaluate_payload({**payload, "roman_variants": True})["corpus_wer"], 0.0)

    def test_validation_errors(self):
        bad = [
            "not a dict",
            {},
            {"reference": "x"},
            {"reference": 1, "hypothesis": "x"},
            {"pairs": []},
            {"pairs": [{"reference": "x"}]},
            {"pairs": ["x"]},
            {"reference": "x", "hypothesis": "y", "normalize": "yes"},
            {"reference": "x" * 20001, "hypothesis": "y"},
        ]
        for payload in bad:
            with self.assertRaises(ValidationError, msg=repr(payload)[:60]):
                evaluate_payload(payload)


class TestStdlibServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_stdlib_server("127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def _request(self, path, body=None, method=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data,
            headers={"Content-Type": "application/json"}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_health_route(self):
        status, body = self._request("/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")

    def test_evaluate_route(self):
        status, body = self._request(
            "/evaluate", {"reference": "میرا نام محمد ہے",
                          "hypothesis": "میرا نام احمد ہے"}, method="POST")
        self.assertEqual(status, 200)
        self.assertEqual(body["corpus_wer"], 0.25)

    def test_evaluate_validation_is_422(self):
        status, body = self._request("/evaluate", {"reference": "x"}, method="POST")
        self.assertEqual(status, 422)
        self.assertIn("detail", body)

    def test_unknown_route_404_and_wrong_method_405(self):
        self.assertEqual(self._request("/nope")[0], 404)
        self.assertEqual(self._request("/evaluate")[0], 405)


@unittest.skipUnless(HAS_FASTAPI, "fastapi not installed (optional [api] extra)")
class TestFastAPIApp(unittest.TestCase):
    def test_app_routes(self):
        from fastapi.testclient import TestClient
        from urdu_asr_eval.service import create_app
        client = TestClient(create_app())
        self.assertEqual(client.get("/health").json()["status"], "ok")
        resp = client.post("/evaluate", json={"reference": "a b", "hypothesis": "a c"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["corpus_wer"], 0.5)
        self.assertEqual(client.post("/evaluate", json={}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
