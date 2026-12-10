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


_SENTENCE_END = (".", "!", "?", "…", "。", "！", "？", '."', '?"', '!"')


def group_sentences(segments: list[Segment], max_duration: float = 25.0, max_chars: int = 400,
                    max_gap: float = 1.0) -> list[list[int]]:
    """Whisper bitta gapni bir necha bo'lakka bo'lib yuborishi mumkin, tarjima esa to'liq gapda
    ancha yaxshi chiqadi. Gap tugamagan bo'laklarni keyingisi bilan bitta guruhga yig'adi.
    Natija: indekslar guruhlari, masalan [[0], [1, 2], [3]]."""
    groups: list[list[int]] = []
    for i, seg in enumerate(segments):
        if groups:
            g = groups[-1]
            first, last = segments[g[0]], segments[g[-1]]
            if (not last.text.rstrip().endswith(_SENTENCE_END)
                    and seg.start - last.end <= max_gap
                    and seg.end - first.start <= max_duration
                    and sum(len(segments[j].text) for j in g) + len(seg.text) <= max_chars):
                g.append(i)
                continue
        groups.append([i])
    return groups


def split_proportional(text: str, weights: list[float]) -> list[str]:
    """Tarjima qilingan gapni asl bo'laklar uzunligiga mos ravishda so'z chegarasidan bo'ladi."""
    words = text.split()
    n = len(weights)
    if n == 1:
        return [text.strip()]
    total = sum(weights) or n
    clen = sum(len(w) + 1 for w in words) or 1
    parts: list[list[str]] = [[] for _ in range(n)]
    acc, k, target = 0.0, 0, weights[0] / total
    for idx, w in enumerate(words):
        remaining_words = len(words) - idx
        remaining_parts = n - k - 1
        # keyingi bo'lakka o'tish: ulush to'lgan bo'lsa yoki qolgan bo'laklarga so'z yetmay qolsa
        if k < n - 1 and parts[k] and (acc / clen >= target or remaining_words <= remaining_parts):
            k += 1
            target += weights[k] / total
        parts[k].append(w)
        acc += len(w) + 1
    return [" ".join(p) for p in parts]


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
