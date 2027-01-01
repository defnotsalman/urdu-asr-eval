"""Benchmark a speech recognizer against a manifest of Urdu utterances.

A manifest is JSONL, one utterance per line::

    {"audio": "clips/001.wav", "reference": "میرا نام محمد ہے", "audio_seconds": 2.4}

``audio_seconds`` is optional; when present the report includes a real-time
factor (RTF = transcribe time / audio duration).

Backends
--------
- ``fake``           -- canned hypotheses from a JSON map {audio: text}.
                        No model, no download; this is what the tests and
                        the offline demo use, and its numbers are labelled
                        as demo numbers, never as Whisper results.
- ``faster-whisper`` -- optional, lazy import (``pip install
                        'urdu-asr-eval[whisper]'``). The model is only
                        loaded/downloaded when you actually run it.
- ``openai-whisper`` -- optional, lazy import, same deal.

CLI::

    python -m urdu_asr_eval.benchmark --manifest examples/benchmark_manifest.jsonl \
        --backend fake --fake-hypotheses examples/fake_hypotheses.json
    python -m urdu_asr_eval.benchmark --manifest my_set.jsonl \
        --backend faster-whisper --model small --language ur
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from .metrics import score


@dataclass(frozen=True)
class BenchmarkItem:
    audio: str
    reference: str
    audio_seconds: float | None = None


class Transcriber(Protocol):
    name: str

    def transcribe(self, audio: str) -> str: ...


class FakeTranscriber:
    """Deterministic stand-in: returns canned text per audio path."""

    name = "fake"

    def __init__(self, hypotheses: dict[str, str] | Callable[[str], str]):
        self._hypotheses = hypotheses

    def transcribe(self, audio: str) -> str:
        if callable(self._hypotheses):
            return self._hypotheses(audio)
        if audio not in self._hypotheses:
            raise KeyError(f"no fake hypothesis for {audio!r}")
        return self._hypotheses[audio]


class FasterWhisperTranscriber:
    """faster-whisper backend; imports and loads the model lazily."""

    name = "faster-whisper"

    def __init__(self, model: str = "small", language: str = "ur",
                 device: str = "auto", compute_type: str = "default"):
        self.model_name = model
        self.language = language
        self._device = device
        self._compute_type = compute_type
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError(
                    "faster-whisper is not installed; run: "
                    "pip install 'urdu-asr-eval[whisper]'"
                ) from exc
            self._model = WhisperModel(self.model_name, device=self._device,
                                       compute_type=self._compute_type)
        return self._model

    def transcribe(self, audio: str) -> str:
        segments, _info = self._load().transcribe(audio, language=self.language)
        return "".join(segment.text for segment in segments).strip()


class OpenAIWhisperTranscriber:
    """openai-whisper backend; imports and loads the model lazily."""

    name = "openai-whisper"

    def __init__(self, model: str = "small", language: str = "ur"):
        self.model_name = model
        self.language = language
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                import whisper
            except ImportError as exc:
                raise RuntimeError(
                    "openai-whisper is not installed; run: pip install openai-whisper"
                ) from exc
            self._model = whisper.load_model(self.model_name)
        return self._model

    def transcribe(self, audio: str) -> str:
        result = self._load().transcribe(audio, language=self.language)
        return str(result.get("text", "")).strip()


def load_manifest(path: str | Path) -> list[BenchmarkItem]:
    """Load a JSONL manifest; blank lines and ``#`` comments are skipped."""
    items: list[BenchmarkItem] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: not valid JSON") from exc
        if not isinstance(row, dict) or "audio" not in row or "reference" not in row:
            raise ValueError(f"{path}:{lineno}: each line needs audio and reference")
        seconds = row.get("audio_seconds")
        if seconds is not None and not isinstance(seconds, (int, float)):
            raise ValueError(f"{path}:{lineno}: audio_seconds must be a number")
        items.append(BenchmarkItem(audio=str(row["audio"]),
                                   reference=str(row["reference"]),
                                   audio_seconds=seconds))
    if not items:
        raise ValueError(f"{path}: manifest is empty")
    return items


def run_benchmark(items: list[BenchmarkItem], transcriber: Transcriber, *,
                  normalize_text: bool = True,
                  roman_variants: bool = False) -> dict:
    """Transcribe every item, score it, and return a JSON-ready report."""
    per_item = []
    total_words = total_errors = 0
    wer_sum = cer_sum = latency_sum = 0.0
    audio_seconds_total = 0.0
    for item in items:
        start = time.perf_counter()
        hypothesis = transcriber.transcribe(item.audio)
        latency_ms = (time.perf_counter() - start) * 1000
        result = score(item.reference, hypothesis,
                       normalize_text=normalize_text, roman_variants=roman_variants)
        entry = {
            "audio": item.audio,
            "reference": item.reference,
            "hypothesis": hypothesis,
            "latency_ms": round(latency_ms, 2),
            **result.as_dict(),
        }
        if item.audio_seconds:
            entry["audio_seconds"] = item.audio_seconds
            entry["rtf"] = round((latency_ms / 1000) / item.audio_seconds, 4)
            audio_seconds_total += item.audio_seconds
        per_item.append(entry)
        total_words += result.reference_words
        total_errors += result.substitutions + result.deletions + result.insertions
        wer_sum += result.wer
        cer_sum += result.cer
        latency_sum += latency_ms

    n = len(items)
    report = {
        "backend": getattr(transcriber, "name", type(transcriber).__name__),
        "model": getattr(transcriber, "model_name", None),
        "utterances": n,
        "corpus_wer": round(total_errors / total_words, 4) if total_words else 0.0,
        "mean_wer": round(wer_sum / n, 4),
        "mean_cer": round(cer_sum / n, 4),
        "mean_latency_ms": round(latency_sum / n, 2),
        "options": {"normalize": normalize_text, "roman_variants": roman_variants},
        "per_item": per_item,
    }
    if audio_seconds_total:
        report["corpus_rtf"] = round((latency_sum / 1000) / audio_seconds_total, 4)
    return report


def format_report(report: dict) -> str:
    lines = [
        f"backend={report['backend']}"
        + (f" model={report['model']}" if report.get("model") else "")
        + f" utterances={report['utterances']}",
        f"corpus WER {report['corpus_wer']:.4f}   mean WER {report['mean_wer']:.4f}"
        f"   mean CER {report['mean_cer']:.4f}"
        f"   mean latency {report['mean_latency_ms']:.2f} ms",
    ]
    if "corpus_rtf" in report:
        lines.append(f"corpus RTF {report['corpus_rtf']:.4f}")
    for entry in report["per_item"]:
        lines.append(f"  {entry['audio']}: WER {entry['wer']:.4f}  "
                     f"ref={entry['reference']!r}  hyp={entry['hypothesis']!r}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="urdu-asr-benchmark",
        description="Benchmark a recognizer on a JSONL manifest of Urdu utterances.")
    parser.add_argument("--manifest", required=True, help="JSONL: {audio, reference[, audio_seconds]}")
    parser.add_argument("--backend", choices=["fake", "faster-whisper", "openai-whisper"],
                        default="fake")
    parser.add_argument("--model", default="small", help="Whisper model size (real backends)")
    parser.add_argument("--language", default="ur")
    parser.add_argument("--fake-hypotheses", help="JSON map {audio: hypothesis} for --backend fake")
    parser.add_argument("--roman-variants", action="store_true")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--output", help="Also write the full JSON report here")
    args = parser.parse_args(argv)

    items = load_manifest(args.manifest)
    if args.backend == "fake":
        if not args.fake_hypotheses:
            parser.error("--backend fake needs --fake-hypotheses <json map>")
        hypotheses = json.loads(Path(args.fake_hypotheses).read_text(encoding="utf-8"))
        transcriber: Transcriber = FakeTranscriber(hypotheses)
    elif args.backend == "faster-whisper":
        transcriber = FasterWhisperTranscriber(model=args.model, language=args.language)
    else:
        transcriber = OpenAIWhisperTranscriber(model=args.model, language=args.language)

    try:
        report = run_benchmark(items, transcriber,
                               normalize_text=not args.no_normalize,
                               roman_variants=args.roman_variants)
    except (RuntimeError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(format_report(report))
    if args.output:
        Path(args.output).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"full report -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
