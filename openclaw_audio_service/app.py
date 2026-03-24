from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from .backends import DependencyUnavailableError, TTSBackend, WhisperBackend, ensure_temp_dir
from .config import settings
from .schemas import SpeechRequest, TranscriptSegment, TranscriptVerboseResponse, TranscriptWord

app = FastAPI(title="OpenClaw Audio Service", version="0.1.0")

tts_backend = TTSBackend()
whisper_backend = WhisperBackend()


def require_api_key(authorization: str | None = Header(default=None)) -> None:
    if not settings.api_key:
        return

    expected = f"Bearer {settings.api_key}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/audio/speech", dependencies=[Depends(require_api_key)])
def create_speech(payload: SpeechRequest) -> Response:
    backend_model_name = resolve_tts_model_name(payload.model)
    try:
        speech = tts_backend.synthesize(
            text=payload.input,
            voice=payload.voice or settings.default_voice,
            response_format=payload.response_format,
            speed=payload.speed,
            model_name=backend_model_name,
            instruct=payload.instruct,
            use_ref=payload.use_ref,
            ref_audio=payload.ref_audio,
            ref_text=payload.ref_text,
        )
    except DependencyUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    headers = {
        "Content-Disposition": f'inline; filename="speech.{speech.extension}"',
        "X-Model-Name": backend_model_name,
    }
    return Response(content=speech.audio, media_type=speech.media_type, headers=headers)


def resolve_tts_model_name(requested_model: str | None) -> str:
    if not requested_model:
        return settings.tts_model

    normalized = requested_model.strip()
    compatibility_aliases = {
        "tts-1",
        "tts-1-hd",
        "gpt-4o-mini-tts",
    }
    if normalized in compatibility_aliases:
        return settings.tts_model
    return normalized


@app.post("/v1/audio/transcriptions", dependencies=[Depends(require_api_key)])
async def create_transcription(
    file: UploadFile = File(...),
    model: str = Form(...),
    language: str | None = Form(default=None),
    prompt: str | None = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: float = Form(default=0.0),
    timestamp_granularities: list[str] | None = Form(default=None),
) -> Response:
    del model
    return await _handle_transcription(
        upload=file,
        language=language,
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
        timestamp_granularities=timestamp_granularities or [],
        task="transcribe",
    )


@app.post("/v1/audio/translations", dependencies=[Depends(require_api_key)])
async def create_translation(
    file: UploadFile = File(...),
    model: str = Form(...),
    prompt: str | None = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: float = Form(default=0.0),
) -> Response:
    del model
    return await _handle_transcription(
        upload=file,
        language="en",
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
        timestamp_granularities=[],
        task="translate",
    )


async def _handle_transcription(
    *,
    upload: UploadFile,
    language: str | None,
    prompt: str | None,
    response_format: str,
    temperature: float,
    timestamp_granularities: list[str],
    task: str,
) -> Response:
    suffix = Path(upload.filename or "audio").suffix or ".wav"
    base_temp_dir = ensure_temp_dir()
    temp_dir = Path(tempfile.mkdtemp(prefix="openclaw-whisper-", dir=str(base_temp_dir)))
    temp_path = temp_dir / f"input{suffix}"

    try:
        with temp_path.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)

        want_word_timestamps = "word" in timestamp_granularities
        raw = whisper_backend.transcribe(
            str(temp_path),
            language=language,
            prompt=prompt,
            temperature=temperature,
            word_timestamps=want_word_timestamps,
            task=task,
        )
    except DependencyUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        upload.file.close()
        shutil.rmtree(temp_dir, ignore_errors=True)

    return format_transcription_response(
        raw=raw,
        response_format=response_format,
        task=task,
    )


def format_transcription_response(raw: dict[str, Any], response_format: str, task: str) -> Response:
    text = (raw.get("text") or "").strip()
    if response_format == "text":
        return PlainTextResponse(text)

    if response_format == "json":
        return JSONResponse({"text": text})

    if response_format == "verbose_json":
        segments = [_coerce_segment(item) for item in raw.get("segments", [])]
        words = [_coerce_word(item) for item in raw.get("words", [])]
        payload = TranscriptVerboseResponse(
            task=task,
            language=raw.get("language"),
            duration=raw.get("duration"),
            text=text,
            words=words or None,
            segments=segments or None,
        )
        return JSONResponse(json.loads(payload.model_dump_json()))

    if response_format == "srt":
        return PlainTextResponse(_to_srt(raw.get("segments", [])))

    if response_format == "vtt":
        return PlainTextResponse(_to_vtt(raw.get("segments", [])))

    raise HTTPException(status_code=400, detail=f"Unsupported response_format: {response_format}")


def _coerce_segment(item: dict[str, Any]) -> TranscriptSegment:
    return TranscriptSegment(
        id=item.get("id"),
        seek=item.get("seek"),
        start=float(item.get("start", 0.0)),
        end=float(item.get("end", 0.0)),
        text=item.get("text", ""),
        tokens=item.get("tokens"),
        temperature=item.get("temperature"),
        avg_logprob=item.get("avg_logprob"),
        compression_ratio=item.get("compression_ratio"),
        no_speech_prob=item.get("no_speech_prob"),
    )


def _coerce_word(item: dict[str, Any]) -> TranscriptWord:
    return TranscriptWord(
        word=item.get("word", ""),
        start=float(item.get("start", 0.0)),
        end=float(item.get("end", 0.0)),
    )


def _to_srt(segments: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for index, segment in enumerate(segments, start=1):
        lines.append(str(index))
        lines.append(f"{_format_timestamp(segment.get('start', 0.0), srt=True)} --> {_format_timestamp(segment.get('end', 0.0), srt=True)}")
        lines.append((segment.get("text") or "").strip())
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _to_vtt(segments: list[dict[str, Any]]) -> str:
    lines = ["WEBVTT", ""]
    for segment in segments:
        lines.append(f"{_format_timestamp(segment.get('start', 0.0), srt=False)} --> {_format_timestamp(segment.get('end', 0.0), srt=False)}")
        lines.append((segment.get("text") or "").strip())
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _format_timestamp(seconds: float, *, srt: bool) -> str:
    total_ms = int(round(float(seconds) * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    separator = "," if srt else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{ms:03d}"
