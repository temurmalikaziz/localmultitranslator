"""`lmt prepare` jarayoni: video -> (til aniqlash) -> subtitr -> tarjima -> dublyaj -> mkv."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import audio as A
from .asr import Transcriber
from .dub import DubSettings, build_dub_track, pick_reference
from .langs import iso639_2, lang_name, same_language
from .mt import IdentityTranslator, Translator
from .numbers import normalize_numbers
from .segments import Segment, group_sentences, split_proportional, write_srt
from .tts import Synthesizer

Log = Callable[[str], None]


@dataclass
class PrepareResult:
    source_lang: str
    language_probability: float
    segments: int
    source_srt: Path
    target_srt: Path
    dub_audio: Path | None = None
    muxed: Path | None = None
    timings: dict[str, float] = field(default_factory=dict)


def is_url(s: str) -> bool:
    return bool(re.match(r"^https?://", s))


def fetch_url(url: str, out_dir: Path, log: Log = print) -> Path:
    """yt-dlp orqali videoni yuklab oladi (YouTube va boshqalar)."""
    try:
        import yt_dlp
    except ImportError as e:
        raise RuntimeError("URL uchun yt-dlp kerak: pip install 'localmultitranslator[url]'") from e
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "outtmpl": str(out_dir / "%(title).80s [%(id)s].%(ext)s"),
        "format": "bv*[height<=1080]+ba/b",
        "merge_output_format": "mkv",
        "quiet": True,
        "noprogress": True,
    }
    log(f"Yuklab olinmoqda: {url}")
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloads = info.get("requested_downloads") or []
        if downloads and downloads[0].get("filepath"):
            return Path(downloads[0]["filepath"])
        return Path(ydl.prepare_filename(info))


def _bar(prefix: str, log: Log) -> Callable[[float], None]:
    last = [-1]

    def cb(frac: float) -> None:
        pct = int(frac * 100)
        if pct // 10 != last[0] // 10 or pct == 100 and last[0] != 100:
            last[0] = pct
            log(f"  {prefix}: {pct}%")
    return cb


def _set_voice_reference(tts, voice_ref, original, rate, segments, log) -> None:
    """Ovoz klonlaydigan TTS uchun namunani o'rnatadi: fayl yo'li yoki "original" (videodagi spiker)."""
    if not voice_ref or not hasattr(tts, "set_reference"):
        return
    if voice_ref != "original":
        tts.set_reference(str(voice_ref))
        log(f"    Ovoz namunasi: {voice_ref}")
        return
    clip = pick_reference(original, rate, segments)
    if clip is None:
        log("    Ogohlantirish: asl ovozdan yetarli uzun (3 s+) nutq topilmadi, standart ovoz ishlatiladi")
        return
    import tempfile
    import soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        ref_path = f.name
    try:
        sf.write(ref_path, clip, rate)
        tts.set_reference(ref_path)
    finally:
        Path(ref_path).unlink(missing_ok=True)
    log(f"    Asl spiker ovozi klonlanmoqda ({len(clip) / rate:.1f} s namuna)")


def prepare(
    input_path: Path,
    target: str,
    asr: Transcriber,
    translator: Translator | Callable[[], Translator] | None,
    tts: Synthesizer | None = None,
    source: str | None = None,
    out_dir: Path | None = None,
    do_mux: bool = False,
    dub_settings: DubSettings | None = None,
    audio_stream: int | None = None,
    voice_ref: str | None = None,
    log: Log = print,
) -> PrepareResult:
    A.require_ffmpeg()
    input_path = Path(input_path)
    out_dir = Path(out_dir) if out_dir else input_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / input_path.stem
    t: dict[str, float] = {}

    # 1. ASR + til aniqlash
    t0 = time.perf_counter()
    log("1/4 Audio ajratilmoqda va nutq tanilmoqda...")
    asr_audio = A.load_audio(input_path, A.ASR_RATE, audio_stream)
    tr = asr.transcribe(asr_audio, language=source, progress=_bar("ASR", log))
    del asr_audio
    src = tr.language
    t["asr"] = time.perf_counter() - t0
    how = "berilgan" if source else f"avtomatik aniqlandi, ishonch {tr.language_probability:.0%}"
    log(f"    Til: {lang_name(src)} ({src}) — {how}; {len(tr.segments)} ta gap")
    if not source and tr.language_probability < 0.5:
        log("    DIQQAT: til ishonchsiz aniqlandi. Noto'g'ri bo'lsa, --from <til> bilan qayta ishga tushiring.")
    source_srt = write_srt(Path(f"{stem}.{src}.srt"), tr.segments)

    # 2. Tarjima
    t0 = time.perf_counter()
    if same_language(src, target):
        log("2/4 Manba va maqsad tili bir xil — tarjima o'tkazib yuborildi")
        translated = list(tr.segments)
        dub_segments = list(tr.segments)
    else:
        segs = tr.segments
        groups = group_sentences(segs)
        if translator is None:
            raise RuntimeError("Tarjima backendi tanlanmagan (--mt)")
        if not hasattr(translator, "translate"):  # fabrika: model faqat kerak bo'lganda yuklanadi
            translator = translator()
        log(f"2/4 Tarjima: {src} -> {target}...")
        sentences = [" ".join(segs[i].text.strip() for i in g) for g in groups]
        texts = translator.translate(sentences, src, target, progress=_bar("MT", log))
        translated = []
        # Dublyaj uchun har bir gap bitta yaxlit bo'lak: intonatsiya tabiiy, vaqt oralig'i kengroq
        dub_segments = [Segment(segs[g[0]].start, segs[g[-1]].end, txt, target)
                        for g, txt in zip(groups, texts) if txt.strip()]
        for g, txt in zip(groups, texts):
            pieces = split_proportional(txt, [len(segs[i].text) for i in g])
            translated += [segs[i].with_text(p, target) for i, p in zip(g, pieces) if p]
    t["mt"] = time.perf_counter() - t0
    target_srt = write_srt(Path(f"{stem}.{target}.srt"), translated)
    log(f"    Subtitr: {target_srt}")

    result = PrepareResult(src, tr.language_probability, len(translated), source_srt, target_srt, timings=t)

    # 3. Dublyaj
    if tts is not None:
        t0 = time.perf_counter()
        log("3/4 Ovozli dublyaj yaratilmoqda...")
        s = dub_settings or DubSettings()
        original = A.load_audio(input_path, s.rate, audio_stream)
        _set_voice_reference(tts, voice_ref, original, s.rate, tr.segments, log)
        if target == "uz":  # TTS raqamlarni so'z bilan yaxshiroq o'qiydi: "15-da" -> "o'n beshda"
            dub_segments = [seg.with_text(normalize_numbers(seg.text), seg.lang) for seg in dub_segments]
        track, placements = build_dub_track(original, dub_segments, tts, s, progress=_bar("TTS", log))
        fast = sum(1 for p in placements if p.speedup > 1.01)
        cut = sum(1 for p in placements if p.trimmed)
        result.dub_audio = A.encode_audio(track, s.rate, Path(f"{stem}.{target}.dub.mka"))
        t["tts"] = time.perf_counter() - t0
        log(f"    Audio trek: {result.dub_audio} (tezlashtirilgan: {fast}, qisqartirilgan: {cut})")
    else:
        log("3/4 Dublyaj o'chirilgan (--voice bermadingiz)")

    # 4. Mux
    if do_mux:
        log("4/4 MKV fayl yig'ilmoqda...")
        result.muxed = A.mux(input_path, Path(f"{stem}.{target}.mkv"), result.dub_audio, target_srt,
                             iso639_2(target), title=f"{lang_name(target)} (LMT)")
        log(f"    Tayyor: {result.muxed}")
    return result


__all__ = ["prepare", "PrepareResult", "fetch_url", "is_url", "Segment"]
