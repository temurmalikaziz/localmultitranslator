"""Buyruq qatori: `lmt prepare` va `lmt doctor`."""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

from . import __version__

DATA_DIR = Path(os.environ.get("LMT_HOME", Path.home() / ".local" / "share" / "lmt"))
DEFAULT_NLLB = DATA_DIR / "models" / "nllb-200-distilled-600M-ct2"


def _default_nllb() -> str:
    return os.environ.get("LMT_NLLB_MODEL", str(DEFAULT_NLLB))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lmt", description="LocalMultiTranslator — lokal video tarjimon")
    p.add_argument("--version", action="version", version=f"lmt {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("prepare", help="Videoni oldindan tarjima qilish: subtitr (+ ovoz, + mkv)")
    pr.add_argument("input", help="Video/audio fayl yoki URL (YouTube va h.k.)")
    pr.add_argument("--to", required=True, dest="target", help="Maqsad til, masalan uz, ru, en")
    pr.add_argument("--from", dest="source", default="auto", help="Manba til (standart: auto)")
    pr.add_argument("-o", "--out-dir", type=Path, help="Natijalar papkasi (standart: video yonida)")
    pr.add_argument("--voice", action="store_true", help="Ovozli dublyaj trekini ham yaratish")
    pr.add_argument("--mux", action="store_true", help="Hammasini bitta .mkv faylga yig'ish")
    pr.add_argument("--audio-stream", type=int, help="Videodagi audio trek raqami (0 dan)")

    g = pr.add_argument_group("ASR (nutqni tanish)")
    g.add_argument("--asr-model", default="large-v3-turbo",
                   help="Whisper modeli: tiny/base/small/medium/large-v3/large-v3-turbo yoki papka yo'li")
    g.add_argument("--device", default="auto", help="auto | cpu | cuda")
    g.add_argument("--compute-type", default="default", help="faster-whisper compute_type (int8, float16...)")

    g = pr.add_argument_group("MT (tarjima)")
    g.add_argument("--mt", choices=["nllb", "ollama"], default="nllb")
    g.add_argument("--mt-model", help=f"NLLB CT2 papkasi (standart: $LMT_NLLB_MODEL yoki {DEFAULT_NLLB}) "
                                      "yoki Ollama model nomi (standart: qwen2.5:7b)")
    g.add_argument("--ollama-host", default="http://localhost:11434")

    g = pr.add_argument_group("TTS (ovoz)")
    g.add_argument("--tts", choices=["piper", "mms"], default="piper")
    g.add_argument("--tts-model", help="Piper: .onnx fayl; MMS: HF ID yoki papka "
                                       "(standart: facebook/mms-tts-uzb-script_cyrillic)")
    g.add_argument("--duck", type=float, default=0.25, help="Gapirganda asl ovoz balandligi 0..1 (standart 0.25)")
    g.add_argument("--max-speedup", type=float, default=1.4, help="TTS'ni maksimal tezlashtirish (standart 1.4)")

    sub.add_parser("doctor", help="Muhitni tekshirish: ffmpeg, kutubxonalar, GPU, modellar")
    return p


def make_translator(args):
    if args.mt == "ollama":
        from .mt import OllamaTranslator
        return OllamaTranslator(model=args.mt_model or "qwen2.5:7b", host=args.ollama_host)
    from .mt import NLLBTranslator
    return NLLBTranslator(args.mt_model or _default_nllb(), device=args.device)


def make_tts(args):
    if args.tts == "mms":
        from .tts import MMSTTS
        dev = "cuda" if args.device == "cuda" else "cpu"
        return MMSTTS(args.tts_model or "facebook/mms-tts-uzb-script_cyrillic", device=dev)
    from .tts import PiperTTS
    if not args.tts_model:
        raise SystemExit("Piper uchun --tts-model <ovoz.onnx> bering (README: 'Ovoz modellari').")
    return PiperTTS(args.tts_model)


def cmd_prepare(args) -> int:
    from .asr import FasterWhisperASR
    from .dub import DubSettings
    from .langs import same_language
    from .pipeline import fetch_url, is_url, prepare

    src = None if args.source == "auto" else args.source
    inp = args.input
    if is_url(inp):
        path = fetch_url(inp, args.out_dir or Path.cwd())
    else:
        path = Path(inp).expanduser()
        if not path.exists():
            print(f"Fayl topilmadi: {path}", file=sys.stderr)
            return 2

    # Og'ir modellarni boshida yuklaymiz — xato bo'lsa, uzoq ASR'dan oldin bilinadi
    tts = make_tts(args) if args.voice else None
    translator = None if (src and same_language(src, args.target)) else make_translator(args)
    print(f"Whisper modeli yuklanmoqda: {args.asr_model}")
    asr = FasterWhisperASR(args.asr_model, device=args.device, compute_type=args.compute_type)

    res = prepare(path, args.target, asr, translator, tts, source=src, out_dir=args.out_dir,
                  do_mux=args.mux, audio_stream=args.audio_stream,
                  dub_settings=DubSettings(duck_gain=args.duck, max_speedup=args.max_speedup))
    total = sum(res.timings.values())
    times = ", ".join(f"{k} {v:.1f}s" for k, v in res.timings.items())
    print(f"\nTayyor ({total:.1f}s: {times})")
    return 0


def cmd_doctor(_args) -> int:
    ok = True

    def row(name: str, good: bool, detail: str = "") -> None:
        nonlocal ok
        print(f"  [{'OK' if good else '--'}] {name}{(' — ' + detail) if detail else ''}")

    print(f"lmt {__version__}, Python {sys.version.split()[0]}")
    print("Asboblar:")
    for tool in ("ffmpeg", "ffprobe"):
        found = shutil.which(tool)
        ok &= bool(found)
        row(tool, bool(found), found or "o'rnatilmagan (majburiy)")
    print("Kutubxonalar:")
    for mod, extra, need in [("faster_whisper", "asr", True), ("ctranslate2", "nllb", False),
                             ("sentencepiece", "nllb", False), ("piper_tts", "piper", False),
                             ("transformers", "mms", False), ("yt_dlp", "url", False)]:
        has = importlib.util.find_spec(mod) is not None
        ok &= has or not need
        row(mod, has, "" if has else f"pip install 'localmultitranslator[{extra}]'")
    print("Qurilma:")
    try:
        import ctranslate2
        n = ctranslate2.get_cuda_device_count()
        row("CUDA GPU", n > 0, f"{n} ta" if n else "topilmadi — CPU ishlatiladi (small/medium model tavsiya)")
    except Exception:
        row("CUDA GPU", False, "ctranslate2 yo'q, tekshirib bo'lmadi")
    print("Modellar:")
    nllb = Path(_default_nllb()).expanduser()
    row("NLLB (standart yo'l)", (nllb / "model.bin").exists(), str(nllb))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "prepare":
            return cmd_prepare(args)
        return cmd_doctor(args)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        print(f"Xato: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
