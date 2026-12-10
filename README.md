# localmultitranslator (`lmt`)

Lokal (oflayn) ishlaydigan video tarjimon. Videodagi tilni o'zi aniqlaydi, siz tanlagan tilga
tarjima qiladi va natijani **subtitr** (`.srt`) hamda **ovozli dublyaj** (qo'shimcha audio trek)
qilib beradi. Kino va YouTube videolarini ko'rish uchun.

- Bozor tahlili, arxitektura va ish rejasi: [docs/ANALIZ.md](docs/ANALIZ.md)
- Holat: **1-bosqich** — `lmt prepare` (videoni oldindan tayyorlash). Jonli rejim keyingi bosqichda.

## Qanday ishlaydi

```
video/URL ─▶ ffmpeg ─▶ Whisper (faster-whisper + Silero VAD, tilni avto-aniqlash)
                         │
                         ├─▶ video.<asl-til>.srt
                         ▼
                  Tarjima: NLLB-200 (CTranslate2) yoki lokal LLM (Ollama)
                         │
                         ├─▶ video.<til>.srt
                         ▼  (--voice)
                  TTS: Chatterbox/MMS/Piper ─▶ tezlikni moslash (atempo) ─▶ ducking + aralashtirish
                         │
                         ├─▶ video.<til>.dub.mka
                         ▼  (--mux)
                  video.<til>.mkv  (video + dublyaj [default] + asl audio + subtitr, qayta kodlashsiz)
```

## O'rnatish

Talablar: Python 3.10+, [ffmpeg](https://ffmpeg.org/download.html). NVIDIA GPU bo'lsa, ancha tez ishlaydi.

```bash
git clone https://github.com/temurmalikaziz/localmultitranslator
cd localmultitranslator
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e '.[all]'          # asr + nllb + piper + yt-dlp
lmt doctor                       # nima o'rnatilgan, nima yetishmayotganini ko'rsatadi
```

## Modellarni tayyorlash (bir marta, internet kerak)

**1. Whisper** — birinchi ishga tushirishda avtomatik yuklanadi (`--asr-model large-v3-turbo`).
GPU bo'lmasa, `--asr-model small` yoki `medium` ishlating.
To'liq oflayn ishlash uchun model papkasini ko'rsatish mumkin: `--asr-model /yo'l/whisper-large-v3-turbo`.

**2. NLLB-200 tarjima modeli** (CTranslate2 formatiga o'tkaziladi):

```bash
pip install transformers torch
ct2-transformers-converter --model facebook/nllb-200-distilled-600M \
  --output_dir ~/.local/share/lmt/models/nllb-200-distilled-600M-ct2 \
  --quantization int8 --copy_files sentencepiece.bpe.model
```

Sifatliroq tarjima uchun `facebook/nllb-200-distilled-1.3B` ni xuddi shunday o'tkazib,
`--mt-model <papka>` yoki `LMT_NLLB_MODEL=<papka>` bilan ko'rsating.
NLLB litsenziyasi **CC-BY-NC** — faqat notijorat foydalanish uchun.

Muqobil: **Ollama** orqali lokal LLM (kontekstni yaxshiroq tushunadi, lekin sekinroq):

```bash
ollama pull qwen2.5:7b
lmt prepare kino.mp4 --to uz --mt ollama --mt-model qwen2.5:7b
```

**3. Ovoz (TTS)**:
- **O'zbekcha, tabiiyroq talaffuz**: Chatterbox —
  [`Abduqayum/uzbek-tts-natural-speech-chatterbox`](https://huggingface.co/Abduqayum/uzbek-tts-natural-speech-chatterbox)
  (MIT, audiokitob o'qigan bitta diktor ovozi). Paket `torch==2.6` ni talab qiladi, alohida muhitga o'rnating:
  ```bash
  uv venv -p 3.12 .venv-cb && VIRTUAL_ENV=.venv-cb uv pip install -e '.[asr,nllb,chatterbox]'
  .venv-cb/bin/lmt prepare kino.mp4 --to uz --voice --tts chatterbox --mux
  ```
  Birinchi ishga tushirishda ~3.2 GB model yuklanadi. **Tezlik**: CPU'da ~4–6x real vaqt
  (1 daqiqa nutq ≈ 5–6 daqiqa), amalda NVIDIA GPU kerak. Audioga Resemble AI ko'rinmas suv belgisi qo'shadi.
  - `--voice-ref ovoz.wav` — shu ovoz bilan gapiradi (5–10 s toza o'zbekcha nutq eng yaxshi natija beradi).
  - `--voice-ref original` — videodagi spiker ovozini klonlaydi. Bu ovoz o'xshash chiqadi, lekin
    spiker boshqa tilda gapirsa, uning urg'usi ham o'tadi: sinovda tushunarlilik pasaydi
    (CER 0.17 → 0.30). Butun video uchun bitta ovoz ishlatiladi, shuning uchun ko'p qahramonli filmga mos emas.
- **O'zbekcha, tez**: Meta MMS — `pip install -e '.[mms]'`, keyin `--tts mms` (standart model
  `facebook/mms-tts-uzb-script_cyrillic`, birinchi marta yuklanadi; lotin matn avtomatik kirillga o'giriladi).
  Litsenziya CC-BY-NC.
- Piper'da hozircha o'zbek ovozi **yo'q** (rus, ingliz, turk, qozoq va boshqalar bor).
- **Rus, ingliz va boshqalar**: [Piper ovozlari](https://huggingface.co/rhasspy/piper-voices) —
  `.onnx` va `.onnx.json` fayllarini yuklab, `--tts piper --tts-model ru_RU-irina-medium.onnx`.

## Foydalanish

```bash
# Faqat o'zbekcha subtitr (til avtomatik aniqlanadi)
lmt prepare kino.mp4 --to uz

# --to berilmasa, qaysi tilga tarjima qilishni so'raydi
lmt prepare kino.mp4

# Subtitr + o'zbekcha ovoz + hammasi bitta mkv faylda
lmt prepare kino.mp4 --to uz --voice --tts mms --mux

# YouTube videosi, rus tiliga, Piper ovozi bilan
lmt prepare "https://youtu.be/..." --to ru --voice --tts-model ru_RU-irina-medium.onnx --mux -o ~/Videos

# GPU'siz kompyuter
lmt prepare kino.mp4 --to uz --asr-model small   # CPU'da avtomatik int8
```

Tayyor fayllarni ko'rish:

```bash
mpv kino.uz.mkv                                            # --mux bilan
mpv kino.mp4 --audio-file=kino.uz.dub.mka --sub-file=kino.uz.srt
```

VLC: *Audio → Audio Track* va *Subtitle → Sub Track* menyularidan tanlang.

Foydali sozlamalar: `--duck 0.15` (gapirganda asl ovoz balandligi), `--max-speedup 1.4`
(tarjima ovozi uzun bo'lsa, eng ko'pi bilan necha marta tezlashtiriladi), `--audio-stream N`
(videoda bir nechta audio trek bo'lsa).

## Ishlab chiqish

```bash
pip install -e '.[dev]'
pytest            # haqiqiy ffmpeg bilan, lekin soxta (fake) ASR/MT/TTS modellar bilan
```

```
lmt/
  cli.py        # lmt prepare / lmt doctor
  pipeline.py   # prepare jarayoni
  asr.py        # faster-whisper
  mt.py         # NLLB (CTranslate2), Ollama
  tts.py        # Piper, MMS, Chatterbox
  translit.py   # o'zbek lotin -> kirill
  dub.py        # joylashtirish, tezlashtirish, ducking, aralashtirish
  audio.py      # ffmpeg yordamchi funksiyalari, mux
  segments.py   # Segment, SRT
  langs.py      # til kodlari (Whisper <-> NLLB <-> ISO 639-2)
```
