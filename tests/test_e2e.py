"""To'liq `prepare` jarayoni: haqiqiy ffmpeg (ajratish, atempo, encode, mux), soxta modellar bilan."""
import json
import subprocess

import numpy as np
import pytest

from lmt.asr import Transcript
from lmt.audio import load_audio, probe_duration
from lmt.pipeline import prepare
from lmt.segments import Segment

pytestmark = pytest.mark.skipif(subprocess.run(["which", "ffmpeg"], capture_output=True).returncode,
                                reason="ffmpeg yo'q")


class FakeASR:
    def transcribe(self, audio, language=None, progress=None):
        assert audio.dtype == np.float32 and abs(audio.size / 16000 - 6.0) < 0.1
        segs = [Segment(0.5, 2.0, "Hello there.", "en"), Segment(2.5, 3.5, "How are you?", "en"),
                Segment(4.0, 5.5, "Fine, thanks.", "en")]
        return Transcript(segs, language or "en", 0.97)


class FakeMT:
    def __init__(self):
        self.calls = []

    def translate(self, texts, src, tgt, progress=None):
        self.calls.append((list(texts), src, tgt))
        return [f"[{tgt}] {t}" for t in texts]


class FakeTTS:
    """Har bir gap uchun 22.05 kHz sinus; 2-gap ataylab uzun (tezlashtirishni tekshirish uchun)."""
    def __init__(self):
        self.n = 0

    def synthesize(self, text):
        self.n += 1
        dur = 1.8 if self.n == 2 else 0.8
        t = np.arange(int(22050 * dur)) / 22050
        return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 22050


@pytest.fixture
def video(tmp_path):
    p = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=160x90:d=6",
                    "-f", "lavfi", "-i", "sine=frequency=220:duration=6:sample_rate=48000",
                    "-shortest", "-c:v", "libx264", "-c:a", "aac", "-ac", "2", str(p)], check=True)
    return p


def test_prepare_full(video, tmp_path):
    out = tmp_path / "out"
    mt = FakeMT()
    res = prepare(video, "uz", FakeASR(), mt, FakeTTS(), out_dir=out, do_mux=True, log=lambda *_: None)

    assert res.source_lang == "en" and res.segments == 3
    assert mt.calls[0][1:] == ("en", "uz")
    srt = res.target_srt.read_text(encoding="utf-8")
    assert "[uz] Hello there." in srt and "00:00:00,500 --> 00:00:02,000" in srt
    assert res.source_srt.name == "clip.en.srt" and "How are you?" in res.source_srt.read_text()

    # dublyaj treki: uzunligi asl video bilan bir xil, gaplar joyida ovoz bor
    dub = load_audio(res.dub_audio, 24000)
    assert abs(dub.size / 24000 - 6.0) < 0.1
    seg = lambda a, b: float(np.sqrt(np.mean(dub[int(a * 24000):int(b * 24000)] ** 2)))
    orig = load_audio(video, 24000)
    rms = lambda x, a, b: float(np.sqrt(np.mean(x[int(a * 24000):int(b * 24000)] ** 2)))
    assert seg(0.6, 1.2) > rms(orig, 0.6, 1.2) * 0.9  # TTS qo'shilgan
    assert abs(seg(5.8, 6.0) - rms(orig, 5.8, 6.0)) < 0.02  # oxirida asl ovoz qaytgan

    # mkv: video + dublyaj (default) + asl audio + subtitr
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json",
                                      str(res.muxed)], capture_output=True, check=True).stdout)
    kinds = [s["codec_type"] for s in info["streams"]]
    assert kinds == ["video", "audio", "audio", "subtitle"]
    assert info["streams"][1]["tags"]["language"] == "uzb"
    assert info["streams"][1]["disposition"]["default"] == 1
    assert info["streams"][3]["tags"]["language"] == "uzb"
    assert abs(probe_duration(res.muxed) - 6.0) < 0.2


def test_same_language_skips_mt(video, tmp_path):
    res = prepare(video, "en", FakeASR(), None, None, out_dir=tmp_path, log=lambda *_: None)
    assert "Hello there." in res.target_srt.read_text() and res.dub_audio is None


def _streams(path):
    return json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
                                     capture_output=True, check=True).stdout)["streams"]


SRT = "1\n00:00:01,000 --> 00:00:02,000\nOriginal sub\n"
ASS = """[Script Info]
ScriptType: v4.00+

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,{\\b1}Styled{\\b0} sub
"""


@pytest.mark.parametrize("container,sub_codec,expect", [("mp4", "mov_text", "subrip"), ("mkv", "ass", "ass")])
def test_mux_keeps_source_subtitles(tmp_path, container, sub_codec, expect):
    sub = tmp_path / ("s.srt" if sub_codec == "mov_text" else "s.ass")
    sub.write_text(SRT if sub_codec == "mov_text" else ASS, encoding="utf-8")
    src = tmp_path / f"movie.{container}"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=160x90:d=4",
                    "-f", "lavfi", "-i", "sine=frequency=220:duration=4", "-i", str(sub),
                    "-map", "0", "-map", "1", "-map", "2", "-shortest",
                    "-c:v", "libx264", "-c:a", "aac", "-c:s", sub_codec, str(src)], check=True)
    res = prepare(src, "uz", FakeASR4(), FakeMT(), FakeTTS(), out_dir=tmp_path / "o", do_mux=True,
                  log=lambda *_: None)
    st = _streams(res.muxed)
    audio = [s for s in st if s["codec_type"] == "audio"]
    subs = [s for s in st if s["codec_type"] == "subtitle"]
    assert [a["disposition"]["default"] for a in audio] == [1, 0]
    assert [s["codec_name"] for s in subs] == [expect, "subrip"]
    assert subs[1]["tags"]["language"] == "uzb"


class FakeASR4(FakeASR):
    def transcribe(self, audio, language=None, progress=None):
        return Transcript([Segment(0.5, 1.5, "Hi.", "en"), Segment(2.0, 3.0, "Bye.", "en")], "en", 0.9)


class FakeASRSplit(FakeASR):
    """Bitta gap ikki bo'lakka bo'lingan (birinchisi nuqtasiz)."""
    def transcribe(self, audio, language=None, progress=None):
        return Transcript([Segment(0.5, 2.0, "He tells us that at this", "en"),
                           Segment(2.0, 3.5, "festive season it rains.", "en"),
                           Segment(4.0, 5.5, "Fine.", "en")], "en", 0.9)


def test_dub_uses_whole_sentences(video, tmp_path):
    tts = FakeTTS()
    res = prepare(video, "uz", FakeASRSplit(), FakeMT(), tts, out_dir=tmp_path, log=lambda *_: None)
    assert tts.n == 2  # 2 ta gap -> 2 ta TTS chaqiruvi
    blocks = res.target_srt.read_text().strip().split("\n\n")
    assert len(blocks) == 3  # subtitr asl 3 bo'lak vaqti bilan qoladi


class FakeCloningTTS(FakeTTS):
    def __init__(self):
        super().__init__()
        self.refs = []

    def set_reference(self, path):
        import soundfile as sf
        data, rate = sf.read(path)
        self.refs.append(len(data) / rate)


def test_voice_ref_original_clones_speaker(video, tmp_path):
    tts = FakeCloningTTS()
    logs = []
    prepare(video, "uz", FakeASRSplit(), FakeMT(), tts, out_dir=tmp_path,
            voice_ref="original", log=logs.append)
    assert len(tts.refs) == 1 and 3.0 <= tts.refs[0] <= 10.0
    assert any("klonlanmoqda" in str(m) for m in logs)
