"""Nutqni tanish (ASR) va tilni avtomatik aniqlash."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from .segments import Segment


@dataclass
class Transcript:
    segments: list[Segment]
    language: str
    language_probability: float


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray, language: str | None = None,
                   progress: Callable[[float], None] | None = None) -> Transcript: ...


class FasterWhisperASR:
    """faster-whisper (CTranslate2). `model` — o'lcham nomi (masalan 'large-v3-turbo', 'small')
    yoki oldindan yuklab olingan model papkasi (oflayn ishlash uchun)."""

    def __init__(self, model: str = "large-v3-turbo", device: str = "auto",
                 compute_type: str = "default", beam_size: int = 5):
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise RuntimeError("faster-whisper o'rnatilmagan: pip install 'localmultitranslator[asr]'") from e
        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        self.beam_size = beam_size

    def transcribe(self, audio: np.ndarray, language: str | None = None,
                   progress: Callable[[float], None] | None = None) -> Transcript:
        seg_iter, info = self.model.transcribe(
            audio,
            language=language,  # None => avtomatik aniqlash
            beam_size=self.beam_size,
            vad_filter=True,  # Silero VAD: musiqa/jimlikdagi "gallyutsinatsiya"ni kamaytiradi
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
            language_detection_segments=4,  # kino musiqa bilan boshlansa ham tilni to'g'ri topish uchun
        )
        lang = info.language
        total = max(info.duration, 1e-6)
        segments: list[Segment] = []
        for s in seg_iter:
            if getattr(s, "no_speech_prob", 0.0) > 0.8 and getattr(s, "avg_logprob", 0.0) < -1.0:
                continue
            text = s.text.strip()
            if text:
                segments.append(Segment(float(s.start), float(s.end), text, lang))
            if progress:
                progress(min(1.0, s.end / total))
        return Transcript(segments, lang, float(info.language_probability))
