"""Backend o'ramlarining (wrapper) mantiqi — haqiqiy modellarsiz, soxta obyektlar bilan."""
import sys
import types
from types import SimpleNamespace

import numpy as np

from lmt import asr as asr_mod
from lmt.mt import NLLBTranslator


def test_nllb_token_format(tmp_path, monkeypatch):
    (tmp_path / "model.bin").write_bytes(b"")
    (tmp_path / "sentencepiece.bpe.model").write_bytes(b"")
    seen = {}

    class FakeCT2:
        def __init__(self, path, device):
            pass

        def translate_batch(self, sources, target_prefix, **kw):
            seen["sources"], seen["prefix"] = sources, target_prefix
            return [SimpleNamespace(hypotheses=[["uzn_Latn", "▁Salom", "!"]]) for _ in sources]

    class FakeSP:
        def __init__(self, model_file):
            pass

        def encode(self, text, out_type):
            return ["▁" + w for w in text.split()]

        def decode(self, tokens):
            return "".join(tokens).replace("▁", " ")

    monkeypatch.setitem(sys.modules, "ctranslate2", types.SimpleNamespace(Translator=FakeCT2))
    monkeypatch.setitem(sys.modules, "sentencepiece", types.SimpleNamespace(SentencePieceProcessor=FakeSP))
    out = NLLBTranslator(tmp_path).translate(["Hello world"], "en", "uz")
    assert seen["sources"] == [["eng_Latn", "▁Hello", "▁world", "</s>"]]
    assert seen["prefix"] == [["uzn_Latn"]]
    assert out == ["Salom!"]


def test_faster_whisper_wrapper(monkeypatch):
    calls = {}

    class FakeModel:
        def __init__(self, model, device, compute_type):
            calls["init"] = (model, device, compute_type)

        def transcribe(self, audio, **kw):
            calls["kw"] = kw
            segs = [SimpleNamespace(start=0.0, end=1.0, text=" Salom ", no_speech_prob=0.1, avg_logprob=-0.2),
                    SimpleNamespace(start=1.0, end=2.0, text=" ...", no_speech_prob=0.95, avg_logprob=-1.5),
                    SimpleNamespace(start=2.0, end=3.0, text="  ", no_speech_prob=0.1, avg_logprob=-0.2)]
            return iter(segs), SimpleNamespace(language="uz", language_probability=0.91, duration=3.0)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    tr = asr_mod.FasterWhisperASR("small").transcribe(np.zeros(16000, np.float32))
    assert calls["kw"]["language"] is None and calls["kw"]["vad_filter"] is True
    assert tr.language == "uz" and [s.text for s in tr.segments] == ["Salom"]
