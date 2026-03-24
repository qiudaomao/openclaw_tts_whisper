from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

from scripts.openclaw_whisper_cli import build_parser, build_request, main


class FakeResponse:
    def __init__(self, *, text: str, status_code: int = 200, content_type: str = "application/json") -> None:
        self.text = text
        self.status_code = status_code
        self.headers = {"content-type": content_type}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import httpx

            raise httpx.HTTPStatusError("boom", request=None, response=self)

    def json(self):
        return json.loads(self.text)


class FakeClient:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def post(self, url, headers=None, data=None, files=None):
        self.calls.append({"url": url, "headers": headers, "data": data, "files": files})
        return self.response


class WhisperCliTests(unittest.TestCase):
    def test_build_request_transcription(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["--api-url", "http://127.0.0.1:8000", "--api-key", "hello", "-l", "zh", "demo.wav"])
        with tempfile.TemporaryDirectory() as temp_dir:
            audio = Path(temp_dir) / "demo.wav"
            audio.write_bytes(b"fake")
            args.input = str(audio)
            url, headers, data, file_tuple = build_request(args, audio)
            self.assertEqual(url, "http://127.0.0.1:8000/v1/audio/transcriptions")
            self.assertEqual(headers["Authorization"], "Bearer hello")
            self.assertEqual(data["language"], "zh")
            self.assertEqual(file_tuple[0], "demo.wav")
            file_tuple[1].close()

    def test_build_request_translation_with_v1_base(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["--api-url", "http://127.0.0.1:8000/v1", "--translate", "demo.wav"])
        with tempfile.TemporaryDirectory() as temp_dir:
            audio = Path(temp_dir) / "demo.wav"
            audio.write_bytes(b"fake")
            args.input = str(audio)
            url, headers, data, file_tuple = build_request(args, audio)
            self.assertEqual(url, "http://127.0.0.1:8000/v1/audio/translations")
            self.assertNotIn("language", data)
            file_tuple[1].close()

    def test_main_prints_text_from_json(self) -> None:
        fake_client = FakeClient(FakeResponse(text='{"text":"hello world"}'))
        with tempfile.TemporaryDirectory() as temp_dir:
            audio = Path(temp_dir) / "demo.wav"
            audio.write_bytes(b"fake")
            stdout = io.StringIO()
            with patch("scripts.openclaw_whisper_cli.httpx.Client", return_value=fake_client):
                with redirect_stdout(stdout):
                    rc = main_with_args([str(audio)])
        self.assertEqual(rc, 0)
        self.assertEqual(stdout.getvalue().strip(), "hello world")

    def test_main_writes_txt_output(self) -> None:
        fake_client = FakeClient(FakeResponse(text='{"text":"ni hao"}'))
        with tempfile.TemporaryDirectory() as temp_dir:
            audio = Path(temp_dir) / "demo.wav"
            audio.write_bytes(b"fake")
            with patch("scripts.openclaw_whisper_cli.httpx.Client", return_value=fake_client):
                rc = main_with_args(["--output-txt", str(audio)])
            self.assertEqual(rc, 0)
            self.assertEqual(audio.with_suffix(".txt").read_text(encoding="utf-8").strip(), "ni hao")


def main_with_args(argv: list[str]) -> int:
    with patch("sys.argv", ["openclaw_whisper_cli.py", *argv]):
        return main()


if __name__ == "__main__":
    unittest.main()
