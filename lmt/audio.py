"""ffmpeg yordamida audio bilan ishlash: ajratib olish, tezlikni o'zgartirish, yozish, mux."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

ASR_RATE = 16_000  # Whisper uchun
MIX_RATE = 24_000  # dublyaj treki uchun (mono). 2 soatlik kino ~0.7 GB float32


class FFmpegError(RuntimeError):
    pass


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise FFmpegError(f"'{tool}' topilmadi. ffmpeg o'rnating: https://ffmpeg.org/download.html")


def _run(cmd: list[str], input_bytes: bytes | None = None) -> bytes:
    proc = subprocess.run(cmd, input=input_bytes, capture_output=True)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-5:]
        raise FFmpegError(f"{cmd[0]} xato bilan tugadi:\n" + "\n".join(tail))
    return proc.stdout


def probe_duration(path: Path) -> float:
    out = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)])
    return float(json.loads(out)["format"]["duration"])


def load_audio(path: Path, rate: int, stream: int | None = None) -> np.ndarray:
    """Faylning audio yo'lagini mono float32 massiv sifatida o'qiydi."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path)]
    if stream is not None:
        cmd += ["-map", f"0:a:{stream}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"]
    return np.frombuffer(_run(cmd), dtype=np.float32).copy()


def atempo_filter(rate: float) -> str:
    """atempo faqat 0.5..2.0 oralig'ini qabul qiladi, shuning uchun zanjir quriladi."""
    if rate <= 0:
        raise ValueError("rate > 0 bo'lishi kerak")
    parts = []
    r = rate
    while r > 2.0:
        parts.append(2.0)
        r /= 2.0
    while r < 0.5:
        parts.append(0.5)
        r /= 0.5
    parts.append(r)
    return ",".join(f"atempo={p:.6f}" for p in parts)


def change_tempo(samples: np.ndarray, rate: int, factor: float) -> np.ndarray:
    """Ovoz balandligini (pitch) o'zgartirmasdan tezlashtiradi (factor>1) yoki sekinlashtiradi."""
    if abs(factor - 1.0) < 1e-3 or samples.size == 0:
        return samples
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", "-",
        "-filter:a", atempo_filter(factor),
        "-f", "f32le", "-ar", str(rate), "-ac", "1", "-",
    ]
    out = _run(cmd, samples.astype(np.float32).tobytes())
    return np.frombuffer(out, dtype=np.float32).copy()


def resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.float32)
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-f", "f32le", "-ar", str(src_rate), "-ac", "1", "-i", "-",
        "-f", "f32le", "-ar", str(dst_rate), "-ac", "1", "-",
    ]
    out = _run(cmd, samples.astype(np.float32).tobytes())
    return np.frombuffer(out, dtype=np.float32).copy()


def encode_audio(samples: np.ndarray, rate: int, out_path: Path) -> Path:
    """Massivni fayl qilib yozadi (.mka/.opus -> Opus, .m4a -> AAC, .flac, .wav)."""
    out_path = Path(out_path)
    ext = out_path.suffix.lower()
    codec = {".mka": "libopus", ".opus": "libopus", ".ogg": "libopus", ".m4a": "aac",
             ".flac": "flac", ".wav": "pcm_s16le"}.get(ext, "libopus")
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", "-",
        "-c:a", codec,
    ]
    if codec == "libopus":
        cmd += ["-b:a", "96k"]
    cmd.append(str(out_path))
    _run(cmd, np.clip(samples, -1.0, 1.0).astype(np.float32).tobytes())
    return out_path


def probe_streams(path: Path) -> list[dict]:
    out = _run(["ffprobe", "-v", "error", "-show_entries", "stream=index,codec_type,codec_name",
                "-of", "json", str(path)])
    return json.loads(out).get("streams", [])


def mux(video: Path, out_path: Path, dub_audio: Path | None, srt: Path | None,
        lang3: str, title: str = "LMT") -> Path:
    """Asl video + qo'shimcha audio trek + subtitr -> bitta .mkv (qayta kodlashsiz).
    Dublyaj trek birinchi (default) audio qilib belgilanadi. Asl subtitrlar (PGS, VobSub, ASS)
    va shriftlar o'zgarishsiz ko'chiriladi; faqat mp4'dagi mov_text srt'ga o'giriladi."""
    streams = probe_streams(video)
    src_audio = [s for s in streams if s.get("codec_type") == "audio"]
    src_subs = [s for s in streams if s.get("codec_type") == "subtitle"]

    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video)]
    n = 1
    audio_idx = sub_idx = None
    if dub_audio:
        cmd += ["-i", str(dub_audio)]
        audio_idx, n = n, n + 1
    if srt:
        cmd += ["-i", str(srt)]
        sub_idx, n = n, n + 1
    cmd += ["-map", "0:v?"]
    if audio_idx is not None:
        cmd += ["-map", f"{audio_idx}:a"]
    cmd += ["-map", "0:a?", "-map", "0:s?"]
    if sub_idx is not None:
        cmd += ["-map", f"{sub_idx}:s"]
    cmd += ["-map", "0:t?", "-c", "copy"]
    for i, s in enumerate(src_subs):
        if s.get("codec_name") == "mov_text":
            cmd += [f"-c:s:{i}", "srt"]
    if audio_idx is not None:
        cmd += ["-metadata:s:a:0", f"language={lang3}", "-metadata:s:a:0", f"title={title}",
                "-disposition:a:0", "default"]
        for k in range(1, len(src_audio) + 1):
            cmd += [f"-disposition:a:{k}", "0"]
    if sub_idx is not None:
        j = len(src_subs)
        cmd += [f"-metadata:s:s:{j}", f"language={lang3}", f"-metadata:s:s:{j}", f"title={title}"]
    cmd.append(str(out_path))
    _run(cmd)
    return Path(out_path)
