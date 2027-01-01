"""HTTP scoring service: FastAPI when available, stdlib fallback otherwise.

The request/response logic lives in framework-agnostic functions
(:func:`evaluate_payload`, :func:`health_payload`) so it is fully testable
without any web framework installed. :func:`create_app` builds the FastAPI
app (``pip install urdu-asr-eval[api]``); :func:`serve` falls back to a
stdlib ``http.server`` implementation exposing the exact same routes:

- ``GET  /health``    -> ``{"status": "ok", "version": ...}``
- ``POST /evaluate``  -> corpus + per-utterance WER/CER

``POST /evaluate`` accepts either a single pair::

    {"reference": "...", "hypothesis": "..."}

or a batch::

    {"pairs": [{"reference": "...", "hypothesis": "..."}, ...],
     "normalize": true, "roman_variants": false, "align": false}
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from . import __version__
from .alignment import align, format_alignment
from .metrics import score

MAX_PAIRS = 1000
MAX_TEXT_CHARS = 20_000
MAX_BODY_BYTES = 2_000_000


class ValidationError(ValueError):
    """Raised for malformed evaluate payloads; maps to HTTP 422."""


def health_payload() -> dict:
    return {"status": "ok", "service": "urdu-asr-eval", "version": __version__}


def _check_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"{field} must be a string")
    if len(value) > MAX_TEXT_CHARS:
        raise ValidationError(f"{field} exceeds {MAX_TEXT_CHARS} characters")
    return value


def _check_bool(payload: dict, field: str, default: bool) -> bool:
    value = payload.get(field, default)
    if not isinstance(value, bool):
        raise ValidationError(f"{field} must be a boolean")
    return value


def _extract_pairs(payload: Any) -> list[tuple[str, str]]:
    if not isinstance(payload, dict):
        raise ValidationError("request body must be a JSON object")
    if "pairs" in payload:
        raw = payload["pairs"]
        if not isinstance(raw, list) or not raw:
            raise ValidationError("pairs must be a non-empty list")
        if len(raw) > MAX_PAIRS:
            raise ValidationError(f"pairs exceeds the {MAX_PAIRS} utterance limit")
        pairs = []
        for i, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ValidationError(f"pairs[{i}] must be an object")
            if "reference" not in item or "hypothesis" not in item:
                raise ValidationError(f"pairs[{i}] needs reference and hypothesis")
            pairs.append((
                _check_text(item["reference"], f"pairs[{i}].reference"),
                _check_text(item["hypothesis"], f"pairs[{i}].hypothesis"),
            ))
        return pairs
    if "reference" in payload and "hypothesis" in payload:
        return [(
            _check_text(payload["reference"], "reference"),
            _check_text(payload["hypothesis"], "hypothesis"),
        )]
    raise ValidationError("give reference/hypothesis or a pairs list")


def evaluate_payload(payload: Any) -> dict:
    """Validate ``payload`` and return the scoring response dict.

    Raises :class:`ValidationError` on any malformed input.
    """
    pairs = _extract_pairs(payload)
    normalize_text = _check_bool(payload, "normalize", True)
    roman_variants = _check_bool(payload, "roman_variants", False)
    include_align = _check_bool(payload, "align", False)

    per_utterance = []
    total_words = total_errors = 0
    wer_sum = cer_sum = 0.0
    for ref, hyp in pairs:
        result = score(ref, hyp, normalize_text=normalize_text,
                       roman_variants=roman_variants)
        entry = {"reference": ref, "hypothesis": hyp, **result.as_dict()}
        if include_align:
            ops = align(ref, hyp, normalize_text=normalize_text,
                        roman_variants=roman_variants)
            entry["alignment"] = [op.as_dict() for op in ops]
            entry["alignment_view"] = format_alignment(ops)
        per_utterance.append(entry)
        total_words += result.reference_words
        total_errors += result.substitutions + result.deletions + result.insertions
        wer_sum += result.wer
        cer_sum += result.cer

    n = len(pairs)
    return {
        "utterances": n,
        "corpus_wer": round(total_errors / total_words, 4) if total_words else 0.0,
        "mean_wer": round(wer_sum / n, 4),
        "mean_cer": round(cer_sum / n, 4),
        "options": {"normalize": normalize_text,
                    "roman_variants": roman_variants, "align": include_align},
        "per_utterance": per_utterance,
    }


# ---------------------------------------------------------------- FastAPI --

def create_app():
    """Build the FastAPI app. Requires the ``api`` extra."""
    try:
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import JSONResponse
    except ImportError as exc:  # pragma: no cover - exercised via skip test
        raise RuntimeError(
            "FastAPI is not installed; run: pip install 'urdu-asr-eval[api]' "
            "or use the stdlib server via serve(..., force_stdlib=True)"
        ) from exc

    app = FastAPI(title="urdu-asr-eval", version=__version__,
                  description="WER/CER scoring for Urdu and Roman Urdu ASR transcripts.")

    @app.get("/health")
    def health() -> dict:
        return health_payload()

    @app.post("/evaluate")
    async def evaluate(request: Request):
        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="request body is not valid JSON")
        try:
            return evaluate_payload(payload)
        except ValidationError as exc:
            return JSONResponse(status_code=422, content={"detail": str(exc)})

    return app


# ------------------------------------------------------- stdlib fallback --

class _Handler(BaseHTTPRequestHandler):
    server_version = f"urdu-asr-eval/{__version__}"

    def log_message(self, *args):  # keep test/CLI output clean
        pass

    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            self._send(200, health_payload() if "health" in self.path else {
                **health_payload(),
                "routes": {"GET /health": "liveness", "POST /evaluate": "score transcripts"},
            })
        elif self.path.rstrip("/") == "/evaluate":
            self._send(405, {"detail": "use POST /evaluate"})
        else:
            self._send(404, {"detail": f"no route for {self.path}"})

    def do_POST(self):
        if self.path.rstrip("/") != "/evaluate":
            self._send(404, {"detail": f"no route for {self.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            self._send(400, {"detail": "empty request body"})
            return
        if length > MAX_BODY_BYTES:
            self._send(413, {"detail": f"body exceeds {MAX_BODY_BYTES} bytes"})
            return
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send(400, {"detail": "request body is not valid JSON"})
            return
        try:
            self._send(200, evaluate_payload(payload))
        except ValidationError as exc:
            self._send(422, {"detail": str(exc)})


def make_stdlib_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _Handler)


def serve(host: str = "127.0.0.1", port: int = 8000, *, force_stdlib: bool = False) -> None:
    """Run the service, preferring FastAPI+uvicorn when installed."""
    if not force_stdlib:
        try:
            import uvicorn  # noqa: F401
            app = create_app()
        except (ImportError, RuntimeError):
            pass
        else:
            uvicorn.run(app, host=host, port=port)
            return
    server = make_stdlib_server(host, port)
    print(f"urdu-asr-eval (stdlib server) on http://{host}:{port}  "
          f"POST /evaluate  GET /health")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
