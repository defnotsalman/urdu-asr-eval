# urdu-asr-eval

WER/CER scoring for Urdu and Roman Urdu speech recognition transcripts.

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

No runtime dependencies. Python 3.10+.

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

## Tests

```bash
python -m unittest discover -s tests -v
```

## Roadmap

- [x] Alignment view (which words were substituted/deleted/inserted)
- [x] Roman Urdu spelling-variant handling (opt-in `--roman-variants`)
- [ ] FastAPI service for scoring uploaded transcript files
- [ ] Benchmarks against Whisper outputs on a small Urdu test set
