from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    input: str | None = Field(default=None, min_length=1)
    text: str | None = Field(default=None, min_length=1)
    message: str | None = Field(default=None, min_length=1)
    voice: str | None = None
    instruct: str | None = None
    use_ref: bool | None = None
    ref_audio: str | None = None
    ref_text: str | None = None
    response_format: str = "wav"
    speed: float = Field(default=1.0, gt=0.0, le=4.0)

    @model_validator(mode="after")
    def validate_text_source(self) -> "SpeechRequest":
        if not self.input:
            self.input = self.text or self.message
        if not self.input:
            raise ValueError("One of 'input', 'text', or 'message' is required.")
        return self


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
