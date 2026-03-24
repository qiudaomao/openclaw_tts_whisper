from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    host: str = os.getenv("OPENCLAW_AUDIO_HOST", "0.0.0.0")
    port: int = int(os.getenv("OPENCLAW_AUDIO_PORT", "8000"))
    api_key: str | None = os.getenv("OPENCLAW_AUDIO_API_KEY")
    tts_model: str = os.getenv(
        "OPENCLAW_TTS_MODEL",
        "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
    )
    whisper_model: str = os.getenv(
        "OPENCLAW_WHISPER_MODEL",
        "mlx-community/whisper-large-v3-mlx",
    )
    default_voice: str = os.getenv("OPENCLAW_TTS_VOICE", "alloy")
    default_lang_code: str = os.getenv("OPENCLAW_TTS_LANG_CODE", "zh")
    default_ref_audio: str | None = os.getenv("OPENCLAW_TTS_REF_AUDIO")
    default_ref_text: str | None = os.getenv("OPENCLAW_TTS_REF_TEXT")
    default_audio_format: str = os.getenv("OPENCLAW_TTS_RESPONSE_FORMAT", "wav")
    temp_dir: str = os.getenv("OPENCLAW_AUDIO_TMPDIR", "/tmp/openclaw-audio-service")
    sample_rate: int = int(os.getenv("OPENCLAW_TTS_SAMPLE_RATE", "24000"))


settings = Settings()
