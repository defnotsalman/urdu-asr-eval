"""Command line interface: score a reference/hypothesis pair or files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .alignment import align, format_alignment
from .metrics import score


def _read_lines(path: str) -> list[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="urdu-asr-eval",
        description="WER/CER for Urdu and Roman Urdu ASR transcripts.",
    )
    parser.add_argument("--reference", help="Reference transcript (single utterance)")
    parser.add_argument("--hypothesis", help="Hypothesis transcript (single utterance)")
    parser.add_argument("--reference-file", help="Text file, one reference per line")
    parser.add_argument("--hypothesis-file", help="Text file, one hypothesis per line")
    parser.add_argument("--no-normalize", action="store_true", help="Score raw text as-is")
    parser.add_argument("--align", action="store_true", help="Include per-utterance word alignment (REF/HYP/S-D-I view)")
    parser.add_argument("--roman-variants", action="store_true", help="Treat common Roman Urdu spelling variants (achha/acha, boht/bohat) as the same word")
    parser.add_argument("--serve", action="store_true", help="Run the HTTP scoring service (FastAPI if installed, else stdlib)")
    parser.add_argument("--host", default="127.0.0.1", help="Host for --serve")
    parser.add_argument("--port", type=int, default=8000, help="Port for --serve")
    args = parser.parse_args(argv)

    if args.serve:
        from .service import serve
        serve(args.host, args.port)
        return 0

    if args.reference_file or args.hypothesis_file:
        if not (args.reference_file and args.hypothesis_file):
            parser.error("--reference-file and --hypothesis-file must be used together")
        references = _read_lines(args.reference_file)
        hypotheses = _read_lines(args.hypothesis_file)
        if len(references) != len(hypotheses):
            parser.error(
                f"line count mismatch: {len(references)} references vs {len(hypotheses)} hypotheses"
            )
        pairs = list(zip(references, hypotheses))
    elif args.reference is not None and args.hypothesis is not None:
        pairs = [(args.reference, args.hypothesis)]
    else:
        parser.error("give --reference/--hypothesis or --reference-file/--hypothesis-file")

    results = [score(ref, hyp, normalize_text=not args.no_normalize, roman_variants=args.roman_variants) for ref, hyp in pairs]
    total_words = sum(r.reference_words for r in results)
    total_errors = sum(r.substitutions + r.deletions + r.insertions for r in results)
    per_utterance = []
    for (ref, hyp), result in zip(pairs, results):
        entry = result.as_dict()
        if args.align:
            ops = align(ref, hyp, normalize_text=not args.no_normalize, roman_variants=args.roman_variants)
            entry["alignment"] = [op.as_dict() for op in ops]
            entry["alignment_view"] = format_alignment(ops)
        per_utterance.append(entry)
    summary = {
        "utterances": len(results),
        "corpus_wer": round(total_errors / total_words, 4) if total_words else 0.0,
        "mean_wer": round(sum(r.wer for r in results) / len(results), 4),
        "mean_cer": round(sum(r.cer for r in results) / len(results), 4),
        "per_utterance": per_utterance,
    }
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
