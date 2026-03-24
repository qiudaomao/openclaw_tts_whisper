from __future__ import annotations

import contextlib
import io
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import glob

import numpy as np
import soundfile as sf

from .config import settings


class DependencyUnavailableError(RuntimeError):
    """Raised when an optional runtime dependency is not installed."""


@dataclass
class SpeechResult:
    audio: bytes
    media_type: str
    extension: str


class TTSBackend:
    def __init__(self, model_name: str | None = None, sample_rate: int | None = None) -> None:
        self.model_name = model_name or settings.tts_model
        self.sample_rate = sample_rate or settings.sample_rate
        self._models: dict[str, Any] = {}

    def _ensure_model(self, model_name: str) -> Any:
        if model_name in self._models:
            return self._models[model_name]

        try:
            from mlx_audio.tts.utils import load_model
        except ImportError as exc:
            raise DependencyUnavailableError(
                "mlx-audio is not installed. Run `pip install -e .` first."
            ) from exc

        model = load_model(model_name)
        self._models[model_name] = model
        return model

    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        response_format: str = "wav",
        speed: float = 1.0,
        model_name: str | None = None,
        instruct: str | None = None,
        use_ref: bool | None = None,
        ref_audio: str | None = None,
        ref_text: str | None = None,
    ) -> SpeechResult:
        resolved_model_name = model_name or self.model_name
        model = self._ensure_model(resolved_model_name)
        should_use_ref = self._should_use_ref(resolved_model_name, use_ref=use_ref)
        resolved_ref_audio = ref_audio if ref_audio is not None else self._resolve_default_ref_audio()
        resolved_ref_text = ref_text if ref_text is not None else settings.default_ref_text
        resolved_instruct = instruct
        if not resolved_instruct and self._is_voice_design_model(resolved_model_name):
            resolved_instruct = voice
        audio, sample_rate = self._generate_waveform(
            model=model,
            text=text,
            voice=voice or settings.default_voice,
            speed=speed,
            lang_code=settings.default_lang_code,
            ref_audio=resolved_ref_audio if should_use_ref else None,
            ref_text=resolved_ref_text if should_use_ref else None,
            instruct=resolved_instruct,
        )
        normalized_format = normalize_response_format(response_format)
        return encode_audio(audio=audio, sample_rate=sample_rate, response_format=normalized_format)

    def _generate_waveform(
        self,
        model: Any,
        text: str,
        voice: str,
        speed: float,
        lang_code: str,
        ref_audio: str | None,
        ref_text: str | None,
        instruct: str | None,
    ) -> tuple[np.ndarray, int]:
        try:
            from mlx_audio.tts.generate import generate_audio
        except ImportError as exc:
            raise DependencyUnavailableError(
                "mlx-audio is not installed. Run `pip install -e .` first."
            ) from exc

        base_temp_dir = ensure_temp_dir()
        temp_dir = Path(tempfile.mkdtemp(prefix="openclaw-tts-", dir=str(base_temp_dir)))
        file_prefix = temp_dir / "speech"
        captured = io.StringIO()
        kwargs: dict[str, Any] = {
            "model": model,
            "text": text,
            "voice": voice,
            "speed": speed,
            "lang_code": lang_code,
            "stt_model": settings.whisper_model,
            "file_prefix": str(file_prefix),
            "audio_format": "wav",
            "join_audio": True,
            "verbose": False,
        }
        if ref_audio:
            kwargs["ref_audio"] = ref_audio
        if ref_text:
            kwargs["ref_text"] = ref_text
        if instruct:
            kwargs["instruct"] = instruct
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            result = generate_audio(**kwargs)

        if isinstance(result, np.ndarray):
            return result, self.sample_rate

        if isinstance(result, tuple) and len(result) >= 1:
            maybe_audio = result[0]
            maybe_rate = result[1] if len(result) > 1 and isinstance(result[1], int) else self.sample_rate
            if isinstance(maybe_audio, np.ndarray):
                return maybe_audio, maybe_rate

        candidates = [
            file_prefix.with_suffix(".wav"),
            file_prefix.with_suffix(".flac"),
            file_prefix.with_suffix(".ogg"),
        ]
        candidates.extend(
            Path(path)
            for path in sorted(glob.glob(f"{file_prefix}_*.wav"))
            + sorted(glob.glob(f"{file_prefix}_*.flac"))
            + sorted(glob.glob(f"{file_prefix}_*.ogg"))
        )
        for candidate in candidates:
            if candidate.exists():
                audio, sample_rate = sf.read(candidate, dtype="float32")
                return np.asarray(audio), sample_rate

        details = captured.getvalue().strip()
        if details:
            raise RuntimeError(
                "mlx-audio did not return a waveform or output file. "
                f"Underlying output: {details}"
            )
        raise RuntimeError("mlx-audio did not return a waveform or output file.")

    def _resolve_default_ref_audio(self) -> str | None:
        if not settings.default_ref_audio:
            return None
        ref_path = Path(settings.default_ref_audio).expanduser()
        if ref_path.exists():
            return str(ref_path.resolve())
        return None

    def _should_use_ref(self, model_name: str, *, use_ref: bool | None) -> bool:
        if use_ref is not None:
            return use_ref
        return not self._is_voice_design_model(model_name)

    @staticmethod
    def _is_voice_design_model(model_name: str) -> bool:
        return "voicedesign" in model_name.lower()


class WhisperBackend:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.whisper_model

    def transcribe(
        self,
        audio_path: str,
        *,
        language: str | None = None,
        prompt: str | None = None,
        temperature: float = 0.0,
        word_timestamps: bool = False,
        task: str = "transcribe",
    ) -> dict[str, Any]:
        try:
            import mlx_whisper
        except ImportError as exc:
            raise DependencyUnavailableError(
                "mlx-whisper is not installed. Run `pip install -e .` first."
            ) from exc

        kwargs: dict[str, Any] = {
            "path_or_hf_repo": self.model_name,
            "temperature": temperature,
            "word_timestamps": word_timestamps,
            "task": task,
        }
        if language:
            kwargs["language"] = language
        if prompt:
            kwargs["initial_prompt"] = prompt

        return mlx_whisper.transcribe(audio_path, **kwargs)


def encode_audio(audio: np.ndarray, sample_rate: int, response_format: str) -> SpeechResult:
    normalized = np.asarray(audio, dtype=np.float32)
    if normalized.ndim > 1:
        normalized = normalized.squeeze()

    if response_format == "pcm":
        pcm = np.clip(normalized, -1.0, 1.0)
        pcm = (pcm * 32767.0).astype(np.int16)
        return SpeechResult(
            audio=pcm.tobytes(),
            media_type="audio/pcm",
            extension="pcm",
        )

    format_map = {
        "wav": ("WAV", "audio/wav", "wav"),
        "flac": ("FLAC", "audio/flac", "flac"),
        "ogg": ("OGG", "audio/ogg", "ogg"),
    }
    if response_format not in format_map:
        raise ValueError(f"Unsupported response_format: {response_format}")

    sf_format, media_type, extension = format_map[response_format]
    buffer = io.BytesIO()
    sf.write(buffer, normalized, samplerate=sample_rate, format=sf_format)
    return SpeechResult(audio=buffer.getvalue(), media_type=media_type, extension=extension)


def ensure_temp_dir() -> Path:
    path = Path(settings.temp_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_response_format(response_format: str) -> str:
    normalized = response_format.lower()
    aliases = {
        "wave": "wav",
        "mp3": "wav",
        "aac": "wav",
        "opus": "ogg",
    }
    return aliases.get(normalized, normalized)
