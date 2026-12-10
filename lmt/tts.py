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


def split_for_tts(text: str, max_chars: int = 140) -> list[str]:
    """Matnni gap -> vergul -> so'z bo'yicha max_chars'dan oshmaydigan bo'laklarga bo'ladi.

    Avtoregressiv modellar (Chatterbox) bitta chaqiruvda ~1000 nutq tokenidan ortig'ini
    chiqarmaydi; uzun matn so'z o'rtasida uzilib qolmasligi uchun kerak.
    """
    import re

    def pack(parts: list[str], out: list[str]) -> None:
        cur = ""
        for p in parts:
            cand = f"{cur} {p}" if cur else p
            if len(cand) <= max_chars:
                cur = cand
            else:
                if cur:
                    out.append(cur)
                cur = p
        if cur:
            out.append(cur)

    chunks: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) <= max_chars:
            chunks.append(sent)
            continue
        parts: list[str] = []
        pack(re.split(r"(?<=[,;:])\s+", sent), parts)
        for part in parts:
            if len(part) <= max_chars:
                chunks.append(part)
            else:
                pack(part.split(), chunks)
    return chunks


class ChatterboxUzTTS:
    """O'zbekcha Chatterbox (Abduqayum/uzbek-tts-natural-speech-chatterbox, MIT).

    Tabiiy o'zbekcha talaffuz va ovoz klonlash. CPU'da sekin (~4x real vaqt), GPU tavsiya etiladi.
    `chatterbox-tts` paketi torch==2.6 ni talab qiladi, shuning uchun alohida venv'da o'rnatgan ma'qul.
    """

    rate = 24000
    needs_reference = True  # pipeline asl ovozdan namuna berishi mumkin

    def __init__(self, reference: str | None = None, device: str = "cpu",
                 repo: str = "Abduqayum/uzbek-tts-natural-speech-chatterbox",
                 base_repo: str = "ResembleAI/chatterbox", seed: int = 42,
                 exaggeration: float = 0.5, cfg_weight: float = 0.5,
                 temperature: float = 0.8, repetition_penalty: float = 2.0):
        try:
            import torch
            from chatterbox.models.s3gen import S3Gen
            from chatterbox.models.t3 import T3
            from chatterbox.models.tokenizers import EnTokenizer
            from chatterbox.models.voice_encoder import VoiceEncoder
            from chatterbox.tts import ChatterboxTTS, Conditionals
            from huggingface_hub import snapshot_download
            from safetensors.torch import load_file
        except ImportError as e:
            raise RuntimeError("chatterbox-tts o'rnatilmagan: pip install chatterbox-tts "
                               "(alohida venv tavsiya etiladi, README'ga qarang)") from e
        self.torch = torch
        base = Path(snapshot_download(base_repo, allow_patterns=[
            "ve.safetensors", "s3gen.safetensors", "conds.pt"]))
        uz = Path(snapshot_download(repo, allow_patterns=[
            "t3_finetuned_merged.safetensors", "tokenizer.json", "reference_voice.wav"]))

        ve = VoiceEncoder()
        ve.load_state_dict(load_file(base / "ve.safetensors"))
        t3 = T3()
        t3.hp.text_tokens_dict_size = 2454  # Standard rejimning grafema lug'ati
        t3 = T3(hp=t3.hp)
        missing, _ = t3.load_state_dict(load_file(uz / "t3_finetuned_merged.safetensors"), strict=False)
        if missing:
            raise RuntimeError(f"Chatterbox og'irliklari to'liq yuklanmadi: {missing[:3]}")
        s3gen = S3Gen()
        s3gen.load_state_dict(load_file(base / "s3gen.safetensors"), strict=False)
        conds = Conditionals.load(base / "conds.pt", map_location="cpu")
        self.engine = ChatterboxTTS(t3.to(device).eval(), s3gen.to(device).eval(), ve.to(device).eval(),
                                    EnTokenizer(str(uz / "tokenizer.json")), device, conds=conds.to(device))
        self.default_reference = str(uz / "reference_voice.wav")
        self.seed = seed
        self.kw = dict(exaggeration=exaggeration, cfg_weight=cfg_weight,
                       temperature=temperature, repetition_penalty=repetition_penalty)
        self.reference_set = False
        if reference:
            self.set_reference(reference)

    def set_reference(self, wav_path: str) -> None:
        """Ovoz namunasi (5–10 s toza nutq) — shu ovoz bilan gapiradi."""
        self.engine.prepare_conditionals(wav_path, exaggeration=self.kw["exaggeration"])
        self.reference_set = True

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        if not self.reference_set:
            self.set_reference(self.default_reference)
        pieces = []
        gap = np.zeros(int(0.12 * self.rate), np.float32)
        for i, chunk in enumerate(split_for_tts(text)):
            self.torch.manual_seed(self.seed + i)
            with self.torch.no_grad():
                wav = self.engine.generate(chunk, **{k: v for k, v in self.kw.items()
                                                     if k != "exaggeration"})
            pieces += [wav.squeeze().cpu().numpy().astype(np.float32), gap]
        if not pieces:
            return np.zeros(0, np.float32), self.rate
        return np.concatenate(pieces[:-1]), self.rate
