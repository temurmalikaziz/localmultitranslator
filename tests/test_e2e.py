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
