"""Nutq sintezi (TTS) backendlari. Har biri (float32 mono massiv, sample_rate) qaytaradi."""
from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Protocol

import numpy as np

from .translit import latin_to_cyrillic


class Synthesizer(Protocol):
    def synthesize(self, text: str) -> tuple[np.ndarray, int]: ...


class PiperTTS:
    """Piper (https://github.com/rhasspy/piper, MIT). Juda tez, CPU'da ishlaydi.
    `model` — .onnx fayl (yonida .onnx.json bo'lishi kerak)."""

    def __init__(self, model: str | Path, length_scale: float | None = None):
        try:
            import piper_tts as piper  # piper-tts >= 1.4
        except ImportError:
            try:
                import piper  # eski versiyalar
            except ImportError as e:
                raise RuntimeError("piper-tts o'rnatilmagan: pip install 'localmultitranslator[piper]'") from e
        self._piper = piper
        PiperVoice = piper.PiperVoice
        model = Path(model).expanduser()
        if not model.exists():
            raise FileNotFoundError(f"Piper modeli topilmadi: {model}")
        self.voice = PiperVoice.load(str(model))
        self.rate = int(self.voice.config.sample_rate)
        self.length_scale = length_scale

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        v = self.voice
        if hasattr(v, "synthesize_stream_raw"):  # piper-tts 1.2.x
            kw = {"length_scale": self.length_scale} if self.length_scale else {}
            raw = b"".join(v.synthesize_stream_raw(text, **kw))
            return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0, self.rate
        # piper-tts >= 1.3: synthesize() AudioChunk'lar qaytaradi
        kwargs = {}
        if self.length_scale:
            kwargs["syn_config"] = self._piper.SynthesisConfig(length_scale=self.length_scale)
        chunks = [c.audio_float_array for c in v.synthesize(text, **kwargs)]
        if not chunks:
            return np.zeros(0, np.float32), self.rate
        return np.concatenate(chunks).astype(np.float32), self.rate


class MMSTTS:
    """Meta MMS-TTS (VITS, 1100+ til). O'zbek uchun: facebook/mms-tts-uzb-script_cyrillic
    (kirill yozuvi, shuning uchun lotin matn avtomatik kirillga o'giriladi).
    `model` — HuggingFace ID yoki lokal papka. Litsenziya: CC-BY-NC 4.0."""

    def __init__(self, model: str = "facebook/mms-tts-uzb-script_cyrillic", device: str = "cpu",
                 speaking_rate: float = 1.0):
        try:
            import torch
            from transformers import AutoTokenizer, VitsModel
        except ImportError as e:
            raise RuntimeError("transformers/torch o'rnatilmagan: pip install 'localmultitranslator[mms]'") from e
        self.torch = torch
        self.model = VitsModel.from_pretrained(model).to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.device = device
        self.rate = int(self.model.config.sampling_rate)
        if speaking_rate and speaking_rate != 1.0:
            self.model.speaking_rate = speaking_rate  # atempo'dan ko'ra tabiiyroq tezlik
        # Yozuvni model nomidan emas, lug'atdan aniqlaymiz (fine-tune'lar nomida "cyrillic" bo'lmasligi mumkin)
        vocab = self.tokenizer.get_vocab()
        self.cyrillic = "ш" in vocab and "s" not in vocab

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        if self.cyrillic:
            text = latin_to_cyrillic(text)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        if inputs["input_ids"].shape[-1] == 0:
            return np.zeros(0, np.float32), self.rate
        with self.torch.no_grad():
            wav = self.model(**inputs).waveform[0].cpu().numpy()
        return wav.astype(np.float32), self.rate


def wav_bytes_to_array(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data)) as w:
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            arr = arr.reshape(-1, w.getnchannels()).mean(axis=1)
    return arr, rate
