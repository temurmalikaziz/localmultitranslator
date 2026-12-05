"""Segment turi va SRT yozuvchi."""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Segment:
    start: float  # soniya
    end: float  # soniya
    text: str
    lang: str | None = None  # Whisper til kodi, masalan "en"

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def with_text(self, text: str, lang: str | None = None) -> "Segment":
        return replace(self, text=text, lang=lang if lang is not None else self.lang)


def format_timestamp(seconds: float) -> str:
    """0.5 -> '00:00:00,500' (SRT formati)."""
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def wrap_subtitle(text: str, width: int = 42, max_lines: int = 2) -> str:
    """Matnni subtitr qatorlariga bo'ladi. Juda uzun bo'lsa, kengligini oshiradi
    (matn yo'qolmasligi kerak) va max_lines dan oshmaslikka harakat qiladi."""
    text = " ".join(text.split())
    if not text:
        return ""
    w = width
    while True:
        lines = textwrap.wrap(text, width=w, break_long_words=False, break_on_hyphens=False)
        if len(lines) <= max_lines or w >= len(text):
            return "\n".join(lines)
        w += 4


def to_srt(segments: Iterable[Segment], width: int = 42, max_lines: int = 2) -> str:
    blocks = []
    idx = 0
    for seg in segments:
        body = wrap_subtitle(seg.text, width, max_lines)
        if not body:
            continue
        idx += 1
        end = seg.end if seg.end > seg.start else seg.start + 0.5
        blocks.append(f"{idx}\n{format_timestamp(seg.start)} --> {format_timestamp(end)}\n{body}\n")
    return "\n".join(blocks)


def write_srt(path: Path, segments: Iterable[Segment]) -> Path:
    path = Path(path)
    path.write_text(to_srt(segments), encoding="utf-8")
    return path
