"""Mashina tarjimasi (MT) backendlari."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Protocol, Sequence

from .langs import lang_name, nllb_code


class Translator(Protocol):
    def translate(self, texts: Sequence[str], src: str, tgt: str,
                  progress: Callable[[float], None] | None = None) -> list[str]: ...


class IdentityTranslator:
    """Manba va maqsad tili bir xil bo'lsa ishlatiladi."""

    def translate(self, texts, src, tgt, progress=None):
        return list(texts)


class NLLBTranslator:
    """NLLB-200, CTranslate2 formatiga o'tkazilgan. Papkada model.bin va
    sentencepiece.bpe.model bo'lishi kerak (README'dagi konvertatsiya buyrug'iga qarang).
    Diqqat: NLLB litsenziyasi CC-BY-NC — faqat notijorat foydalanish."""

    def __init__(self, model_dir: str | Path, device: str = "auto", beam_size: int = 4,
                 batch_size: int = 16):
        try:
            import ctranslate2
            import sentencepiece as spm
        except ImportError as e:
            raise RuntimeError("ctranslate2/sentencepiece o'rnatilmagan: pip install 'localmultitranslator[nllb]'") from e
        model_dir = Path(model_dir).expanduser()
        sp_path = model_dir / "sentencepiece.bpe.model"
        if not (model_dir / "model.bin").exists() or not sp_path.exists():
            raise FileNotFoundError(
                f"NLLB modeli topilmadi: {model_dir} (model.bin va sentencepiece.bpe.model kerak). "
                "README.md dagi 'Modellarni tayyorlash' bo'limiga qarang."
            )
        self.translator = ctranslate2.Translator(str(model_dir), device=device)
        self.sp = spm.SentencePieceProcessor(model_file=str(sp_path))
        self.beam_size = beam_size
        self.batch_size = batch_size

    def translate(self, texts, src, tgt, progress=None):
        src_c, tgt_c = nllb_code(src), nllb_code(tgt)
        out: list[str] = []
        texts = list(texts)
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i:i + self.batch_size]
            sources = [[src_c] + self.sp.encode(t, out_type=str) + ["</s>"] for t in chunk]
            results = self.translator.translate_batch(
                sources, target_prefix=[[tgt_c]] * len(chunk), beam_size=self.beam_size,
                max_decoding_length=256,
            )
            for r in results:
                tokens = [t for t in r.hypotheses[0] if t != tgt_c]
                out.append(self.sp.decode(tokens).strip())
            if progress:
                progress(min(1.0, (i + len(chunk)) / max(1, len(texts))))
        return out


class OllamaTranslator:
    """Lokal LLM (Ollama, http://localhost:11434) orqali tarjima. Kontekstni (oldingi gaplarni)
    hisobga oladi, shuning uchun so'zlashuv va idiomalarni yaxshiroq tarjima qiladi."""

    def __init__(self, model: str = "qwen2.5:7b", host: str = "http://localhost:11434",
                 context: int = 2, timeout: float = 120.0):
        self.model, self.host, self.context, self.timeout = model, host.rstrip("/"), context, timeout

    def _chat(self, messages: list[dict]) -> str:
        body = json.dumps({"model": self.model, "messages": messages, "stream": False,
                           "options": {"temperature": 0.2}}).encode()
        req = urllib.request.Request(f"{self.host}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())["message"]["content"].strip()
        except urllib.error.URLError as e:
            raise RuntimeError(f"Ollama'ga ulanib bo'lmadi ({self.host}). `ollama serve` ishlayaptimi?") from e

    def translate(self, texts, src, tgt, progress=None):
        texts = list(texts)
        system = (
            f"You are a professional film subtitle translator. Translate the line from "
            f"{lang_name(src)} ({src}) into {lang_name(tgt)} ({tgt}). Keep it short and natural, "
            f"spoken style, keep names unchanged. For Uzbek use Latin script. "
            f"Reply with the translation only, no quotes, no explanations."
        )
        out: list[str] = []
        for i, text in enumerate(texts):
            prev = texts[max(0, i - self.context):i]
            user = (f"Previous lines (context only, do not translate): {' / '.join(prev)}\n" if prev else "")
            user += f"Line to translate: {text}"
            out.append(self._chat([{"role": "system", "content": system},
                                   {"role": "user", "content": user}]).strip().strip('"'))
            if progress:
                progress((i + 1) / max(1, len(texts)))
        return out
