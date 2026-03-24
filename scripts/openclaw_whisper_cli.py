#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv


load_dotenv()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="whisper-cli compatible wrapper for the OpenClaw audio HTTP service."
    )
    parser.add_argument("input", nargs="?", help="Input audio file path.")
    parser.add_argument("-f", "--file", dest="file", help="Input audio file path.")
    parser.add_argument(
        "-m",
        "--model",
        default=os.getenv("OPENCLAW_WHISPER_CLI_MODEL", "whisper-1"),
        help="Model name exposed to the OpenAI-compatible API.",
    )
    parser.add_argument(
        "-l",
        "--language",
        default=os.getenv("OPENCLAW_WHISPER_CLI_LANGUAGE"),
        help="Language hint, for example zh or en.",
    )
    parser.add_argument(
        "-t",
        "--translate",
        action="store_true",
        help="Translate to English instead of transcribing in-place.",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Optional transcription prompt.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature sent to the service.",
    )
    parser.add_argument(
        "--response-format",
        choices=["text", "json", "verbose_json", "srt", "vtt"],
        default=os.getenv("OPENCLAW_WHISPER_CLI_RESPONSE_FORMAT", "text"),
        help="Requested output format.",
    )
    parser.add_argument(
        "--word-timestamps",
        action="store_true",
        help="Request word timestamps when using verbose_json.",
    )
    parser.add_argument(
        "-o",
        "--output-file",
        default=None,
        help="Write output to this file instead of stdout.",
    )
    parser.add_argument(
        "--output-txt",
        action="store_true",
        help="Write plain text output next to the audio file.",
    )
    parser.add_argument(
        "--output-json",
        action="store_true",
        help="Write JSON output next to the audio file.",
    )
    parser.add_argument(
        "--api-url",
        default=os.getenv("OPENCLAW_WHISPER_CLI_API_URL", "http://127.0.0.1:8000"),
        help="Base URL of the OpenClaw audio service.",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("OPENCLAW_WHISPER_CLI_API_KEY")
        or os.getenv("OPENCLAW_AUDIO_API_KEY"),
        help="Bearer token for the audio service.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.getenv("OPENCLAW_WHISPER_CLI_TIMEOUT", "300")),
        help="HTTP timeout in seconds.",
    )
    return parser


def resolve_input_path(args: argparse.Namespace) -> Path:
    raw = args.file or args.input
    if not raw:
        raise SystemExit("error: missing input audio file")
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"error: input file not found: {path}")
    return path


def build_request(args: argparse.Namespace, audio_path: Path) -> tuple[str, dict[str, str], dict[str, Any], tuple[str, Any, str]]:
    route = "translations" if args.translate else "transcriptions"
    base = args.api_url.rstrip("/")
    if base.endswith("/v1"):
        url = f"{base}/audio/{route}"
    else:
        url = f"{base}/v1/audio/{route}"

    headers: dict[str, str] = {}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    data: dict[str, Any] = {
        "model": args.model,
        "response_format": args.response_format,
        "temperature": str(args.temperature),
    }
    if args.language and not args.translate:
        data["language"] = "zh" #args.language
    if args.prompt:
        data["prompt"] = args.prompt
    if args.word_timestamps:
        data["timestamp_granularities"] = "word"

    mime_type = guess_mime_type(audio_path)
    file_tuple = (audio_path.name, audio_path.open("rb"), mime_type)
    return url, headers, data, file_tuple


def guess_mime_type(path: Path) -> str:
    suffix = path.suffix.lower()
    return {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".mp4": "audio/mp4",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".webm": "audio/webm",
    }.get(suffix, "application/octet-stream")


def write_output(args: argparse.Namespace, audio_path: Path, body: str, parsed_json: Any | None) -> None:
    if args.output_file:
        Path(args.output_file).write_text(body, encoding="utf-8")

    stem = audio_path.with_suffix("")
    if args.output_txt:
        text = parsed_json["text"] if isinstance(parsed_json, dict) and "text" in parsed_json else body
        stem.with_suffix(".txt").write_text(text, encoding="utf-8")

    if args.output_json:
        json_payload = parsed_json if parsed_json is not None else {"text": body}
        stem.with_suffix(".json").write_text(
            json.dumps(json_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    audio_path = resolve_input_path(args)
    url, headers, data, file_tuple = build_request(args, audio_path)

    try:
        with file_tuple[1] as handle:
            files = {"file": (file_tuple[0], handle, file_tuple[2])}
            with httpx.Client(timeout=args.timeout) as client:
                response = client.post(url, headers=headers, data=data, files=files)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text.strip()
        print(detail or str(exc), file=sys.stderr)
        return 1
    except httpx.HTTPError as exc:
        print(f"request failed: {exc}", file=sys.stderr)
        return 1

    body = response.text
    parsed_json: Any | None = None
    content_type = response.headers.get("content-type", "")
    if "application/json" in content_type:
        parsed_json = response.json()
        body = json.dumps(parsed_json, ensure_ascii=False)

    write_output(args, audio_path, body, parsed_json)

    if parsed_json is not None and isinstance(parsed_json, dict) and "text" in parsed_json:
        print(parsed_json["text"])
    else:
        print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
