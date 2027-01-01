import json
import tempfile
import unittest
from pathlib import Path

from urdu_asr_eval.benchmark import (
    BenchmarkItem,
    FakeTranscriber,
    FasterWhisperTranscriber,
    format_report,
    load_manifest,
    main,
    run_benchmark,
)

ITEMS = [
    BenchmarkItem("a.wav", "میرا نام محمد ہے", audio_seconds=2.0),
    BenchmarkItem("b.wav", "main uni ja raha hun", audio_seconds=1.0),
]
FAKE = FakeTranscriber({"a.wav": "میرا نام احمد ہے", "b.wav": "main uni ja raha hun"})


class TestBenchmark(unittest.TestCase):
    def test_run_benchmark_scores_and_corpus(self):
        report = run_benchmark(ITEMS, FAKE)
        self.assertEqual(report["backend"], "fake")
        self.assertEqual(report["utterances"], 2)
        # 1 substitution over 9 reference words (4 Urdu + 5 Roman Urdu).
        self.assertEqual(report["corpus_wer"], 0.1111)
        self.assertEqual(report["per_item"][1]["wer"], 0.0)
        self.assertIn("corpus_rtf", report)
        self.assertGreaterEqual(report["mean_latency_ms"], 0)
        self.assertIn("corpus WER 0.1111", format_report(report))

    def test_fake_callable_and_missing_hypothesis(self):
        report = run_benchmark(ITEMS[:1], FakeTranscriber(lambda _a: "میرا نام محمد ہے"))
        self.assertEqual(report["corpus_wer"], 0.0)
        with self.assertRaises(KeyError):
            run_benchmark(ITEMS, FakeTranscriber({}))

    def test_real_backend_without_package_errors_clearly(self):
        # faster-whisper is an optional extra; if absent the error must say
        # how to install it instead of crashing with ImportError. If it IS
        # installed we do not load/download a model in tests.
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            with self.assertRaisesRegex(RuntimeError, "urdu-asr-eval\\[whisper\\]"):
                FasterWhisperTranscriber().transcribe("a.wav")
        else:
            self.skipTest("faster-whisper installed; not loading a model in tests")

    def test_load_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.jsonl"
            path.write_text(
                '# comment\n\n{"audio": "a.wav", "reference": "salam"}\n'
                '{"audio": "b.wav", "reference": "khuda hafiz", "audio_seconds": 1.5}\n',
                encoding="utf-8")
            items = load_manifest(path)
            self.assertEqual(len(items), 2)
            self.assertEqual(items[1].audio_seconds, 1.5)

    def test_load_manifest_rejects_bad_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            for content in ('{"audio": "a.wav"}\n', "not json\n", ""):
                path = Path(tmp) / "m.jsonl"
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError, msg=content):
                    load_manifest(path)

    def test_cli_fake_backend_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "m.jsonl"
            hyps = Path(tmp) / "h.json"
            out = Path(tmp) / "report.json"
            manifest.write_text('{"audio": "a.wav", "reference": "a b c d"}\n',
                                encoding="utf-8")
            hyps.write_text(json.dumps({"a.wav": "a b c x"}), encoding="utf-8")
            rc = main(["--manifest", str(manifest), "--backend", "fake",
                       "--fake-hypotheses", str(hyps), "--output", str(out)])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out.read_text())["corpus_wer"], 0.25)


if __name__ == "__main__":
    unittest.main()
