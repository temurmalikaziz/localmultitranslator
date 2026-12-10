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
    pr.add_argument("--to", dest="target", help="Maqsad til, masalan uz, ru, en (berilmasa, so'raladi)")
    pr.add_argument("--from", dest="source", default="auto", help="Manba til (standart: auto)")
    pr.add_argument("-o", "--out-dir", type=Path, help="Natijalar papkasi (standart: video yonida)")
    pr.add_argument("--voice", action="store_true", help="Ovozli dublyaj trekini ham yaratish")
    pr.add_argument("--mux", action="store_true", help="Hammasini bitta .mkv faylga yig'ish")
    pr.add_argument("--audio-stream", type=int, help="Videodagi audio trek raqami (0 dan)")

    g = pr.add_argument_group("ASR (nutqni tanish)")
    g.add_argument("--asr-model", default="large-v3-turbo",
                   help="Whisper modeli: tiny/base/small/medium/large-v3/large-v3-turbo yoki papka yo'li")
    g.add_argument("--device", default="auto", help="auto | cpu | cuda")
    g.add_argument("--compute-type", default="auto",
                   help="auto (GPU: float16, CPU: int8) | int8 | float16 | float32 ...")

    g = pr.add_argument_group("MT (tarjima)")
    g.add_argument("--mt", choices=["nllb", "ollama"], default="nllb")
    g.add_argument("--mt-model", help=f"NLLB CT2 papkasi (standart: $LMT_NLLB_MODEL yoki {DEFAULT_NLLB}) "
                                      "yoki Ollama model nomi (standart: qwen2.5:7b)")
    g.add_argument("--ollama-host", default="http://localhost:11434")

    g = pr.add_argument_group("TTS (ovoz)")
    g.add_argument("--tts", choices=["piper", "mms", "chatterbox"], default="piper",
                   help="chatterbox: eng tabiiy o'zbekcha ovoz + klonlash (GPU tavsiya etiladi)")
    g.add_argument("--tts-model", help="Piper: .onnx fayl; MMS: HF ID yoki papka "
                                       "(standart: facebook/mms-tts-uzb-script_cyrillic)")
    g.add_argument("--voice-ref", metavar="WAV|original",
                   help="Chatterbox: shu ovoz bilan gapirish (5–10 s wav) yoki 'original' — "
                        "videodagi spiker ovozini klonlash")
    g.add_argument("--duck", type=float, default=0.15, help="Gapirganda asl ovoz balandligi 0..1 (standart 0.15)")
    g.add_argument("--speaking-rate", type=float, default=1.1,
                   help="TTS gapirish tezligi (MMS uchun, standart 1.1)")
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
    if args.tts == "chatterbox":
        from .tts import ChatterboxUzTTS
        return ChatterboxUzTTS(device="cuda" if args.device == "cuda" else "cpu")
    if args.tts == "mms":
        from .tts import MMSTTS
        dev = "cuda" if args.device == "cuda" else "cpu"
        return MMSTTS(args.tts_model or "facebook/mms-tts-uzb-script_cyrillic", device=dev,
                      speaking_rate=args.speaking_rate)
    from .tts import PiperTTS
    if not args.tts_model:
        raise SystemExit("Piper uchun --tts-model <ovoz.onnx> bering (README: 'Ovoz modellari').")
    return PiperTTS(args.tts_model)


def ask_target() -> str:
    from .langs import LANGS
    if not sys.stdin.isatty():
        raise ValueError("Maqsad tilini --to bilan bering (masalan --to uz)")
    print("Qaysi tilga tarjima qilinsin?")
    codes = list(LANGS)
    for i in range(0, len(codes), 4):
        print("   " + "".join(f"{c:>3} {LANGS[c][1]:<13}" for c in codes[i:i + 4]))
    while True:
        ans = input("Til kodi [uz]: ").strip().lower() or "uz"
        if ans in LANGS or "_" in ans:
            return ans
        print(f"'{ans}' noma'lum. Yuqoridagi kodlardan birini kiriting.")


def resolve_compute(device: str, compute_type: str) -> tuple[str, str]:
    if compute_type != "auto":
        return device, compute_type
    try:
        import ctranslate2
        has_gpu = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        has_gpu = False
    use_gpu = device == "cuda" or (device == "auto" and has_gpu)
    return device, ("float16" if use_gpu else "int8")


def cmd_prepare(args) -> int:
    from .asr import FasterWhisperASR
    from .dub import DubSettings
    from .langs import same_language
    from .pipeline import fetch_url, is_url, prepare

    src = None if args.source == "auto" else args.source
    if not args.target:
        args.target = ask_target()
    inp = args.input
    if is_url(inp):
        path = fetch_url(inp, args.out_dir or Path.cwd())
    else:
        path = Path(inp).expanduser()
        if not path.exists():
            print(f"Fayl topilmadi: {path}", file=sys.stderr)
            return 2

    # Til ma'lum bo'lsa, tarjima modelini boshida yuklaymiz (xato uzoq ASR'dan oldin bilinsin);
    # "auto" bo'lsa — faqat kerak bo'lganda (masalan o'zbekcha videoga o'zbekcha subtitr uchun NLLB shart emas)
    tts = make_tts(args) if args.voice else None
    if src:
        translator = None if same_language(src, args.target) else make_translator(args)
    else:
        translator = lambda: make_translator(args)  # noqa: E731
    device, compute = resolve_compute(args.device, args.compute_type)
    print(f"Whisper modeli yuklanmoqda: {args.asr_model} ({compute})")
    if compute == "int8" and "large" in args.asr_model:
        print("  Maslahat: GPU yo'q — tezroq ishlashi uchun --asr-model small yoki medium ni sinab ko'ring.")
    asr = FasterWhisperASR(args.asr_model, device=device, compute_type=compute)

    res = prepare(path, args.target, asr, translator, tts, source=src, out_dir=args.out_dir,
                  do_mux=args.mux, audio_stream=args.audio_stream, voice_ref=args.voice_ref,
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
                             ("sentencepiece", "nllb", False), ("piper_tts", "piper", False), ("chatterbox", "chatterbox", False),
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
