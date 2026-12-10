"""Dublyaj treki: TTS bo'laklarini vaqt bo'yicha joylashtirish, tezlikni moslash,
asl ovozni pasaytirish (ducking) va aralashtirish."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .audio import MIX_RATE, change_tempo, resample
from .segments import Segment
from .tts import Synthesizer


@dataclass
class DubSettings:
    rate: int = MIX_RATE
    duck_gain: float = 0.15  # gapirilayotganda asl ovoz balandligi (0..1)
    ramp: float = 0.15  # ducking o'tish vaqti, soniya
    max_speedup: float = 1.4  # TTS'ni eng ko'pi bilan necha marta tezlashtirish
    max_delay: float = 1.0  # bo'lak keyingi segmentga necha soniya "kirib ketishi" mumkin
    gap: float = 0.05  # ketma-ket bo'laklar orasidagi minimal pauza
    voice_rms: float = 0.1  # TTS ovozi uchun maqsadli RMS balandlik


@dataclass
class Placement:
    start: int  # namuna (sample) indeksi
    audio: np.ndarray
    speedup: float
    trimmed: bool


def trim_silence(x: np.ndarray, threshold: float = 1e-3, pad: int = 0) -> np.ndarray:
    idx = np.flatnonzero(np.abs(x) > threshold)
    if idx.size == 0:
        return x[:0]
    return x[max(0, idx[0] - pad): idx[-1] + 1 + pad]


def normalize(x: np.ndarray, target_rms: float, peak: float = 0.95) -> np.ndarray:
    if x.size == 0:
        return x
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    if rms < 1e-6:
        return x
    y = x * (target_rms / rms)
    m = float(np.max(np.abs(y)))
    if m > peak:
        y *= peak / m
    return y.astype(np.float32)


def plan_placements(segments: Sequence[Segment], clips: Sequence[np.ndarray], total_samples: int,
                    s: DubSettings) -> list[Placement]:
    """Har bir TTS bo'lagi qayerdan boshlanishini va qanchalik tezlashtirilishini hisoblaydi.
    Qoida: bo'laklar bir-birining ustiga tushmaydi; kechikish to'planib ketmaydi."""
    r = s.rate
    total = total_samples / r
    placements: list[Placement] = []
    cursor = 0.0
    for i, (seg, clip) in enumerate(zip(segments, clips)):
        if clip.size == 0:
            continue
        next_start = segments[i + 1].start if i + 1 < len(segments) else total
        start = max(seg.start, cursor)
        if start >= total:
            break
        avail = max(max(next_start, seg.end) - start, 0.2)
        dur = clip.size / r
        speed = 1.0
        if dur > avail:
            speed = min(dur / avail, s.max_speedup)
            clip = change_tempo(clip, r, speed)
            dur = clip.size / r
        limit = min(max(next_start, seg.end) + s.max_delay, total) - start
        trimmed = False
        if dur > limit:
            n = max(1, int(limit * r))
            clip = clip[:n].copy()
            fade = min(n, int(0.05 * r))
            clip[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            dur, trimmed = n / r, True
        placements.append(Placement(int(round(start * r)), clip, speed, trimmed))
        cursor = start + dur + s.gap
    return placements


def apply_ducking(track: np.ndarray, intervals: Sequence[tuple[int, int]], gain: float, ramp: int) -> None:
    """track'ni joyida (in-place) o'zgartiradi: intervallarda balandlik `gain` gacha tushadi,
    chetlarida `ramp` namunalik silliq o'tish bilan."""
    n = track.size
    if not intervals or n == 0:
        return
    # yaqin intervallarni birlashtirish (ovoz "pompalanmasligi" uchun)
    merged: list[list[int]] = []
    for a, b in sorted(intervals):
        if merged and a - merged[-1][1] <= 2 * ramp:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    for a, b in merged:
        a, b = max(0, a), min(n, b)
        if b <= a:
            continue
        track[a:b] *= gain
        if ramp > 0:
            ra = max(0, a - ramp)
            if a > ra:
                track[ra:a] *= np.linspace(1.0, gain, a - ra + 1, dtype=np.float32)[: a - ra]
            rb = min(n, b + ramp)
            if rb > b:
                track[b:rb] *= np.linspace(gain, 1.0, rb - b + 1, dtype=np.float32)[1:]


def build_dub_track(original: np.ndarray, segments: Sequence[Segment], tts: Synthesizer,
                    settings: DubSettings | None = None,
                    progress: Callable[[float], None] | None = None) -> tuple[np.ndarray, list[Placement]]:
    """`original` — asl audio (mono, settings.rate). Natija: dublyaj qilingan trek va joylashuvlar.
    Xotirani tejash uchun `original` joyida o'zgartiriladi."""
    s = settings or DubSettings()
    clips: list[np.ndarray] = []
    for i, seg in enumerate(segments):
        audio, sr = tts.synthesize(seg.text) if seg.text.strip() else (np.zeros(0, np.float32), s.rate)
        audio = resample(np.asarray(audio, dtype=np.float32), sr, s.rate)
        audio = trim_silence(audio, pad=int(0.02 * s.rate))
        clips.append(normalize(audio, s.voice_rms))
        if progress:
            progress(0.9 * (i + 1) / max(1, len(segments)))
    placements = plan_placements(segments, clips, original.size, s)
    track = original if original.dtype == np.float32 else original.astype(np.float32)
    apply_ducking(track, [(p.start, p.start + p.audio.size) for p in placements],
                  s.duck_gain, int(s.ramp * s.rate))
    for p in placements:
        end = min(track.size, p.start + p.audio.size)
        track[p.start:end] += p.audio[: end - p.start]
    np.clip(track, -1.0, 1.0, out=track)
    if progress:
        progress(1.0)
    return track, placements


def pick_reference(original: np.ndarray, rate: int, segments: list, max_sec: float = 10.0,
                   min_sec: float = 3.0) -> np.ndarray | None:
    """Ovoz klonlash uchun asl audiodan eng uzun uzluksiz nutq bo'lagini (<= max_sec) tanlaydi.

    Ketma-ket segmentlar orasidagi pauza 0.5 s dan kam bo'lsa, bitta bo'lak deb hisoblanadi.
    Hech bo'lmaganda min_sec uzunlikdagi bo'lak topilmasa None qaytaradi.
    """
    runs: list[tuple[float, float]] = []
    for seg in sorted(segments, key=lambda x: x.start):
        if runs and seg.start - runs[-1][1] < 0.5:
            runs[-1] = (runs[-1][0], seg.end)
        else:
            runs.append((seg.start, seg.end))
    if not runs:
        return None
    start, end = max(runs, key=lambda r: r[1] - r[0])
    if end - start < min_sec:
        return None
    end = min(end, start + max_sec)
    clip = original[int(start * rate):int(end * rate)]
    return clip if clip.size >= int(min_sec * rate) else None
