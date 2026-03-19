from __future__ import annotations

import io
import sys
import tempfile
import unittest
import types
from unittest.mock import patch
from pathlib import Path

import numpy as np
import soundfile as sf

from fastapi.testclient import TestClient

from openclaw_audio_service.app import app
from openclaw_audio_service.backends import TTSBackend
from openclaw_audio_service.config import settings


class AudioServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.headers = {}
        if settings.api_key:
            self.headers["Authorization"] = f"Bearer {settings.api_key}"

    def test_speech_endpoint_returns_audio(self) -> None:
        with patch(
            "openclaw_audio_service.app.tts_backend.synthesize",
            return_value=type(
                "SpeechResult",
                (),
                {"audio": b"RIFFdemo", "media_type": "audio/wav", "extension": "wav"},
            )(),
        ):
            response = self.client.post(
                "/v1/audio/speech",
                json={"model": "tts-1", "input": "hello world", "response_format": "wav"},
                headers=self.headers,
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "audio/wav")
        self.assertEqual(response.content, b"RIFFdemo")

    def test_speech_endpoint_accepts_text_alias(self) -> None:
        with patch(
            "openclaw_audio_service.app.tts_backend.synthesize",
            return_value=type(
                "SpeechResult",
                (),
                {"audio": b"RIFFdemo", "media_type": "audio/wav", "extension": "wav"},
            )(),
        ) as synthesize:
            response = self.client.post(
                "/v1/audio/speech",
                json={"model": "tts-1", "text": "hello world", "response_format": "mp3"},
                headers=self.headers,
            )

        self.assertEqual(response.status_code, 200)
        synthesize.assert_called_once()

    def test_transcription_verbose_json(self) -> None:
        raw = {
            "text": "hello world",
            "language": "en",
            "duration": 1.2,
            "segments": [{"id": 0, "start": 0.0, "end": 1.2, "text": "hello world"}],
            "words": [
                {"word": "hello", "start": 0.0, "end": 0.5},
                {"word": "world", "start": 0.5, "end": 1.2},
            ],
        }
        with patch("openclaw_audio_service.app.whisper_backend.transcribe", return_value=raw):
            response = self.client.post(
                "/v1/audio/transcriptions",
                data={
                    "model": "whisper-1",
                    "response_format": "verbose_json",
                    "timestamp_granularities": "word",
                },
                files={"file": ("sample.wav", io.BytesIO(b"fake"), "audio/wav")},
                headers=self.headers,
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["text"], "hello world")
        self.assertEqual(payload["words"][0]["word"], "hello")

    def test_transcription_srt(self) -> None:
        raw = {
            "text": "hello world",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello world"}],
        }
        with patch("openclaw_audio_service.app.whisper_backend.transcribe", return_value=raw):
            response = self.client.post(
                "/v1/audio/transcriptions",
                data={"model": "whisper-1", "response_format": "srt"},
                files={"file": ("sample.wav", io.BytesIO(b"fake"), "audio/wav")},
                headers=self.headers,
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn("00:00:00,000 --> 00:00:01,000", response.text)

    def test_tts_backend_reads_numbered_output_file(self) -> None:
        backend = TTSBackend(sample_rate=24000)
        with tempfile.TemporaryDirectory() as temp_dir:
            def fake_generate_audio(*args, **kwargs):
                prefix = Path(kwargs["file_prefix"])
                output = prefix.parent / f"{prefix.name}_000.wav"
                sf.write(output, np.zeros(240, dtype=np.float32), 24000, format="WAV")
                return None

            fake_generate_module = types.ModuleType("mlx_audio.tts.generate")
            fake_generate_module.generate_audio = fake_generate_audio
            with patch("openclaw_audio_service.backends.ensure_temp_dir", return_value=Path(temp_dir)):
                with patch.object(backend, "_ensure_model", return_value=object()):
                    with patch.dict(sys.modules, {"mlx_audio.tts.generate": fake_generate_module}):
                        result = backend.synthesize("hello")

            self.assertEqual(result.media_type, "audio/wav")
            self.assertGreater(len(result.audio), 0)


if __name__ == "__main__":
    unittest.main()
