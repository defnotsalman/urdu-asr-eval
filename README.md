# urdu-asr-eval

WER/CER scoring for Urdu and Roman Urdu speech recognition transcripts.

![urdu-asr-eval demo](docs/demo.gif)

Most ASR evaluation tools assume English. Urdu transcripts break them in
quiet ways: Arabic diacritics appear and disappear, models emit Arabic
letter forms (ي، ك) where the reference uses Urdu forms (ی، ک), and Roman
Urdu casing/punctuation is inconsistent. This toolkit normalizes both
sides first, then reports word and character error rates with
substitution / deletion / insertion counts.

## Install

```bash
pip install -e .
```

No runtime dependencies for the core scorer. Python 3.10+. Optional extras:
`pip install -e '.[api]'` (FastAPI + uvicorn) and `pip install -e '.[whisper]'`
(faster-whisper). Without them, the HTTP service runs on the stdlib server
and the benchmark runs on its offline fake backend.

## Usage

Single utterance:

```bash
urdu-asr-eval --reference "main uni ja raha hun" --hypothesis "main uni ja raha tha"
```

A file of utterances (one per line, aligned):

```bash
urdu-asr-eval --reference-file examples/reference.txt --hypothesis-file examples/hypothesis.txt
```

See exactly which words went wrong with `--align` (per-utterance
substitution / deletion / insertion view, also in the JSON output):

```bash
urdu-asr-eval --reference "mera naam salman hai" \
              --hypothesis "mera naam salmaan hai aaj" --align
```

```
REF: mera naam salman  hai ***
HYP: mera naam salmaan hai aaj
               S           I
```

As a library:

```python
from urdu_asr_eval import align, format_alignment, score

result = score("میرا نام محمد ہے", "میرا نام احمد ہے")
print(result.wer, result.substitutions)  # 0.25 1
print(format_alignment(align("میرا نام محمد ہے", "میرا نام احمد ہے")))
```

## What normalization does

- Unicode NFC
- Strips Arabic diacritics (tashkeel) and tatweel
- Unifies Arabic/Urdu letter variants (ي→ی, ك→ک, ه→ہ, آ/أ/إ→ا)
- Removes punctuation, lowercases Roman Urdu, collapses whitespace

Use `--no-normalize` (or `normalize_text=False`) to score raw text.

Roman Urdu has no standard spelling, so `--roman-variants` (or
`roman_variants=True`) also maps common spelling variants onto one
canonical form before scoring — `achha`/`acha`, `boht`/`bohat`,
`nhi`/`nahi`, `kese`/`kaise`. It is opt-in on purpose: report strict WER
and variant-normalized WER side by side, so spelling choice is never
silently mixed into recognition quality. Ambiguous forms (`main`, `use`)
are deliberately not mapped.

## HTTP service

```bash
urdu-asr-eval --serve --port 8000        # FastAPI if [api] installed, else stdlib
curl localhost:8000/health
curl -X POST localhost:8000/evaluate -H 'Content-Type: application/json' -d '{
  "pairs": [{"reference": "میرا نام محمد ہے", "hypothesis": "میرا نام احمد ہے"},
            {"reference": "main uni ja raha hun", "hypothesis": "main uni ja raha tha"}],
  "align": true}'
```

Real response (abridged — full response also carries per-word `alignment`
ops and an `alignment_view` per utterance):

```json
{"utterances": 2, "corpus_wer": 0.2222, "mean_wer": 0.225, "mean_cer": 0.1322,
 "options": {"normalize": true, "roman_variants": false, "align": true},
 "per_utterance": [{"reference": "میرا نام محمد ہے", "hypothesis": "میرا نام احمد ہے",
                    "wer": 0.25, "cer": 0.0769, "substitutions": 1, "...": "..."}]}
```

Single-pair bodies (`{"reference": ..., "hypothesis": ...}`) work too.
Malformed input returns `422` with a `detail` message, non-JSON returns
`400`, oversized bodies `413`; batches are capped at 1,000 utterances.
The validation/scoring core (`service.evaluate_payload`) is
framework-agnostic, so the FastAPI app and the stdlib fallback expose
identical behaviour and both are covered by tests (FastAPI tests skip
cleanly when the extra is not installed).

## Whisper benchmark

Score a recognizer against a JSONL manifest
(`{"audio": ..., "reference": ..., "audio_seconds": ...}` per line;
`audio_seconds` is optional and enables RTF):

```bash
# offline demo — canned hypotheses, no model download
urdu-asr-benchmark --manifest examples/benchmark_manifest.jsonl \
    --backend fake --fake-hypotheses examples/fake_hypotheses.json

# real run (needs the [whisper] extra; model downloads on first use)
urdu-asr-benchmark --manifest my_urdu_set.jsonl \
    --backend faster-whisper --model small --language ur --output report.json
# or: --backend openai-whisper
```

Demo output (fake backend — these are pipeline demo numbers, **not**
Whisper results):

```
backend=fake utterances=4
corpus WER 0.1667   mean WER 0.1625   mean CER 0.1256   mean latency 0.00 ms
corpus RTF 0.0000
  clips/001.wav: WER 0.2500  ref='میرا نام محمد ہے'  hyp='میرا نام احمد ہے'
  clips/002.wav: WER 0.2000  ref='main uni ja raha hun'  hyp='main uni ja raha tha'
  clips/003.wav: WER 0.2000  ref='aaj mausam bohat acha hai'  hyp='aaj mausam acha hai'
  clips/004.wav: WER 0.0000  ref='مجھے اردو سیکھنی ہے'  hyp='مجھے اردو سیکھنی ہے'
```

## Architecture

```
normalize.py   Urdu/Roman-Urdu text normalization (+ variants.py spelling map)
alignment.py   Levenshtein word alignment (single DP behind counts + view)
metrics.py     WER/CER Score
cli.py         urdu-asr-eval: single pair, files, --align, --serve
service.py     evaluate_payload core -> FastAPI app / stdlib HTTP fallback
benchmark.py   manifest loader, fake + faster-whisper + openai-whisper
               backends (lazy imports), corpus WER/CER/latency/RTF report
```

## Tests

```bash
python -m unittest discover -s tests -v   # 40 tests (1 skips without [api])
```

## Roadmap

- [x] Alignment view (which words were substituted/deleted/inserted)
- [x] Roman Urdu spelling-variant handling (opt-in `--roman-variants`)
- [x] FastAPI service for scoring transcript pairs/batches (stdlib fallback)
- [x] Whisper benchmark harness (fake offline backend + faster-whisper /
      openai-whisper); next: publish numbers from a real recorded Urdu set

**CV line:** Built urdu-asr-eval, a zero-dependency Python toolkit for
Urdu/Roman-Urdu ASR evaluation — script-aware normalization, WER/CER with
word alignment, a FastAPI scoring service with stdlib fallback, and a
Whisper benchmark harness reporting corpus WER, latency and RTF (40 tests).
