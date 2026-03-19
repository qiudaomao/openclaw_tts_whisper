from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SpeechRequest(BaseModel):
    model: str | None = None
    input: str = Field(min_length=1)
    voice: str | None = None
    response_format: Literal["wav", "flac", "ogg", "pcm"] = "wav"
    speed: float = Field(default=1.0, gt=0.0, le=4.0)


class TranscriptWord(BaseModel):
    word: str
    start: float
    end: float


class TranscriptSegment(BaseModel):
    id: int | None = None
    seek: int | None = None
    start: float
    end: float
    text: str
    tokens: list[int] | None = None
    temperature: float | None = None
    avg_logprob: float | None = None
    compression_ratio: float | None = None
    no_speech_prob: float | None = None


class TranscriptVerboseResponse(BaseModel):
    task: str
    language: str | None = None
    duration: float | None = None
    text: str
    words: list[TranscriptWord] | None = None
    segments: list[TranscriptSegment] | None = None
