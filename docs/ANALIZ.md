# LocalMultiTranslator — bozor tahlili, arxitektura va ish rejasi

> Maqsad: internetsiz, kompyuterning o'zida ishlaydigan "jonli tarjimon". U kino va YouTube
> videolarining ovozini eshitadi, tilini o'zi aniqlaydi, foydalanuvchi tanlagan tilga
> tarjima qiladi va natijani **subtitr** va/yoki **ovoz** (dublyaj) qilib beradi.
> Yandex Browser'dagi video tarjimaga o'xshaydi, lekin lokal ishlaydi.

**Qisqa javob: ha, qilsa bo'ladi.** 2025–2026 yillarda kerakli ochiq modellarning hammasi chiqib bo'lgan:
nutqni tanish (Whisper), tarjima (NLLB / lokal LLM) va nutq sintezi (Piper, MMS-TTS, XTTS).
Qiyin joylar boshqa: **kechikish (latency)**, **o'zbek tilida sifat** va **bir nechta ovozni ajratish**.

---

## 1. Bozor: qanday alternativalar bor

### 1.1 Bulutli (cloud) yechimlar — sifat yaxshi, lekin lokal emas

| Mahsulot | Nima qiladi | Kamchiligi |
|---|---|---|
| **Yandex Browser — video tarjima** | YouTube va boshqa videolarni ovozli tarjima qiladi, jonli efirlarni ham bir necha soniya kechikish bilan tarjima qiladi | Faqat Yandex serveri orqali ishlaydi. Til juftliklari cheklangan (asosan → rus/ingliz/qozoq). O'zbekchaga to'liq dublyaj yo'q. Faqat brauzer ichida ishlaydi |
| **Voice Over Translation (VOT)** — ochiq kodli kengaytma | Yandex funksiyasini Chrome/Firefox'ga olib keladi (MIT litsenziya) | Yandex API'siga bog'liq, lokal emas. 4 soatdan uzun videolarni tarjima qila olmaydi |
| **YouTube auto-translate subtitr** | Avtomatik subtitr + tarjima | Faqat matn, ovoz yo'q. Faqat YouTube'da ishlaydi |
| **Google Chrome Live Caption / Translate** | Brauzerdagi istalgan audio uchun jonli subtitr | Tillar soni cheklangan. Ovozli tarjima yo'q |
| **Microsoft Edge video translate, Windows 11 Live Captions** | Ba'zi tillarga jonli subtitr tarjimasi (Copilot+ PC'larda) | Maxsus NPU talab qiladi. O'zbek tili yo'q |
| **ElevenLabs Dubbing, HeyGen, Rask.ai, Wondershare Virbo** | Professional dublyaj, ovozni klonlash | Pullik, bulutli. Fayl yuklash kerak, real vaqtda ishlamaydi |

### 1.2 Lokal / ochiq kodli yechimlar

| Loyiha | Nima qiladi | Kamchiligi |
|---|---|---|
| **pyVideoTrans** | Nutqni tanish → tarjima (Ollama, M2M100) → dublyaj (F5-TTS, CosyVoice), audio-video sinxronlash. Oflayn ishlaydi | Faylni oldindan qayta ishlaydi (batch). Real vaqtda ishlamaydi |
| **WhisperSubTranslate** | whisper.cpp yordamida SRT subtitr yaratadi va lokal model bilan tarjima qiladi | Faqat subtitr, faqat batch |
| **LLPlayer** (Windows, GPL-3.0) | Pleyer: Whisper bilan lokal subtitr va tarjima, ikki tilli subtitr | Faqat o'z pleyeri ichida ishlaydi. Ovoz yo'q |
| **whisper-burner** | Tizim ovozini ushlab, jonli subtitrni overlay oynada ko'rsatadi | Faqat subtitr, faqat Windows. Katta modellar GPU talab qiladi |
| **Subtide, SubVela, Whishper, auto-subs** | Subtitr yaratish/tahrirlash | Asosan batch rejim |
| **VLC + Whisper** (VideoLAN 2025 yilda CES'da namoyish qilgan) | Pleyer ichida lokal real vaqt subtitr | Barqaror versiyaga hali chiqmagan bo'lishi mumkin |
| **Meta SeamlessStreaming / SeamlessM4T v2** | To'g'ridan-to'g'ri nutqdan nutqqa streaming tarjima | Tadqiqot modeli, CC-BY-NC (tijoratda ishlatib bo'lmaydi). Og'ir, GPU talab qiladi |

### 1.3 Xulosa — bo'sh joy (niche)

Hech bir mahsulot quyidagilarning **hammasini birga** bermaydi:

1. **To'liq lokal** ishlash: maxfiylik, internetsiz, bepul.
2. **Istalgan manba**: brauzer, VLC, Netflix, Telegram videosi. Ya'ni tizim ovozini ushlash.
3. **Tilni avtomatik aniqlash** + tarjima qilinadigan tilni tanlash.
4. **Ham subtitr, ham ovoz**: original ovozni pasaytirib (ducking), ustidan tarjima ovozi.
5. **O'zbek tilini yaxshi qo'llab-quvvatlash.** Bu eng katta raqobat ustunligi: bozorda deyarli yo'q.

---

## 2. Ishlash sxemasi (arxitektura)

```
 ┌──────────────┐   ┌───────────┐   ┌────────────────┐   ┌──────────────┐
 │ Audio ushlash│──▶│ VAD +     │──▶│ ASR (Whisper)  │──▶│ Tarjima (MT) │
 │ (tizim ovozi │   │ segmentlash│   │ + til aniqlash │   │ NLLB / LLM   │
 │  yoki fayl)  │   │ (Silero)  │   │ + vaqt belgisi │   │              │
 └──────────────┘   └───────────┘   └────────────────┘   └──────┬───────┘
                                                                  │
                         ┌────────────────────────────────────────┴───────┐
                         ▼                                                ▼
               ┌───────────────────┐                          ┌────────────────────┐
               │ Subtitr overlay   │                          │ TTS (ovoz sintezi) │
               │ (shaffof oyna,    │                          │ Piper / MMS / XTTS │
               │  doim ustida)     │                          └─────────┬──────────┘
               └───────────────────┘                                    ▼
                                                              ┌────────────────────┐
                                                              │ Audio mikser:      │
                                                              │ originalni pasayt- │
                                                              │ irish + tarjima    │
                                                              │ ovozi, tezlikni    │
                                                              │ moslash            │
                                                              └────────────────────┘
```

### 2.1 Ikki rejim (muhim arxitektura qarori)

| | **A. Jonli rejim (Live)** | **B. Oldindan tayyorlash (Prepare)** |
|---|---|---|
| Manba | Tizim ovozi: istalgan pleyer, brauzer, stream | Lokal fayl (mkv/mp4) yoki URL (yt-dlp orqali) |
| Kechikish | 2–5 soniya | Bir necha daqiqa oldindan ishlanadi, keyin kechikishsiz |
| Sifat | O'rtacha: kontekst kam, gaplar bo'linib ketadi | Yuqori: butun gap konteksti, ovoz va lab sinxronligi yaxshi |
| Natija | Overlay subtitr + jonli ovoz | `.srt` fayl + dublyaj qilingan audio trek (`.mka`) |

Yandex ham asosan **B** usulida ishlaydi: videoni oldindan serverda qayta ishlaydi. Shuning uchun uning ovozi silliq chiqadi.
Kino uchun **B** rejim, YouTube/stream uchun **A** rejim tavsiya etiladi.

### 2.2 Komponentlar va texnologiya tanlovi

| Qatlam | Tavsiya | Muqobil | Izoh |
|---|---|---|---|
| **Audio ushlash** | Windows: WASAPI loopback; macOS: ScreenCaptureKit; Linux: PipeWire/PulseAudio monitor | `soundcard`, `sounddevice` (Python) | Ilova ishlashi uchun drayver o'rnatish shart emas (macOS 13+ da ham) |
| **VAD** (nutq bor-yo'qligini aniqlash) | **Silero VAD** | WebRTC VAD | Musiqa va shovqinni kesadi, gaplarni ajratadi |
| **Ovozni musiqadan ajratish** (ixtiyoriy) | **Demucs / MDX-Net** | — | Kinoda musiqa ko'p bo'lsa, ASR aniqligi sezilarli oshadi. B rejim uchun |
| **ASR + til aniqlash** | **faster-whisper** (CTranslate2), model `large-v3-turbo` | whisper.cpp (CPU/Apple Silicon), Distil-Whisper | Whisper tilni o'zi aniqlaydi (99 til). Streaming uchun `whisper_streaming` / LocalAgreement usuli |
| **Kim gapiryapti** (ixtiyoriy) | pyannote diarization | — | Har bir personajga alohida ovoz berish uchun |
| **Tarjima (MT)** | **NLLB-200 distilled 1.3B** (CTranslate2 orqali): 200 til, `uzn_Latn` bor | Lokal LLM (Ollama): Qwen 2.5/3, Gemma 3, Aya Expanse. MADLAD-400 | LLM kontekstni yaxshiroq tushunadi (idioma, sleng), lekin sekinroq. Ikkalasini sozlamada tanlash mumkin |
| **TTS** | **Piper** (juda tez, CPU'da ishlaydi) | **Meta MMS-TTS** (1100+ til, o'zbek ham bor), XTTS-v2 / F5-TTS / CosyVoice (ovozni klonlash, GPU) | O'zbek tili uchun MMS-TTS yoki o'zimiz Piper modelini o'rgatishimiz kerak bo'lishi mumkin |
| **Vaqtga moslash** | Tarjima ovozini segment uzunligiga moslab tezlatish (`atempo`, 0.9–1.4x) | — | Aks holda ovoz videodan orqada qoladi |
| **Mikser** | Original ovozni 15–25% gacha pasaytirish (ducking) + TTS | — | Yandex uslubi |
| **UI** | **Tauri** (Rust + Web UI) yoki **PySide6/Qt** | Electron | Tray ikonka, shaffof subtitr oynasi, til tanlash |
| **Brauzer integratsiyasi** (2-bosqich) | Chrome/Firefox kengaytmasi → lokal `localhost` servis (WebSocket) | — | YouTube'da video tezligini/pauzasini sinxronlash uchun |
| **Yadro** | Python (tez prototip) → keyin og'ir qismlar C++/Rust'da | — | Python'ni PyInstaller/Nuitka bilan bitta paket qilib chiqarish |

### 2.3 Kechikish byudjeti (A rejim, GPU bilan)

| Bosqich | Taxminiy vaqt |
|---|---|
| Audio bufer + VAD (gap tugashini kutish) | 0.5–1.5 s |
| ASR (`large-v3-turbo`, RTX 3060) | 0.3–0.8 s |
| Tarjima (NLLB 1.3B) | 0.1–0.3 s |
| TTS (Piper) | 0.1–0.3 s |
| **Jami** | **~1.5–3 s** |

Faqat CPU'da (`small`/`base` model) jami 3–6 s bo'ladi va sifat pasayadi.

### 2.4 Kerakli apparat (hardware)

| Daraja | Konfiguratsiya | Nima ishlaydi |
|---|---|---|
| Minimal | 4–8 yadroli CPU, 16 GB RAM | Whisper small + NLLB 600M + Piper. Subtitr yaxshi, ovoz biroz kechikadi |
| Tavsiya | NVIDIA GPU 8 GB VRAM (RTX 3060/4060), 16–32 GB RAM | large-v3-turbo + NLLB 1.3B + Piper/MMS. Jonli rejim bemalol ishlaydi |
| Yuqori | 12–24 GB VRAM yoki Apple M2 Pro/M3+ | + LLM tarjima, ovozni klonlash, diarization |

Disk: modellar uchun ~5–15 GB.

---

## 3. Asosiy xavflar va yechimlar

| Xavf | Yechim |
|---|---|
| **O'zbek tilida ASR sifati past** (Whisper'da o'zbek WER yuqori) | O'zbek nutq datasetlarida fine-tune qilingan Whisper'ni ishlatish (masalan, Common Voice uz, FLEURS, ISSAI USC). Kerak bo'lsa o'zimiz fine-tune qilamiz |
| **O'zbekcha TTS ovozi tabiiy emas** | MMS-TTS bilan boshlash, keyin ochiq o'zbek datasetida Piper/VITS modelini o'rgatish |
| **Jonli rejimda gaplar bo'linib, tarjima buziladi** | LocalAgreement streaming + gap tugaganini kutish + oldingi 1–2 gapni LLM'ga kontekst sifatida berish |
| **Tarjima ovozi original ovozdan uzun** | Matnni qisqartirish (LLM prompt: "qisqa tarjima qil"), TTS tezligini oshirish, B rejimda segmentlarni qayta joylashtirish |
| **Musiqa/effektlar fonida ASR adashadi** | Demucs bilan vokalni ajratish (B rejim), VAD chegarasini sozlash |
| **Whisper "gallyutsinatsiyasi"** (jimlikda matn to'qishi) | VAD'dan o'tmagan bo'laklarni ASR'ga bermaslik, `no_speech_prob` filtri |
| **Litsenziyalar** | SeamlessM4T, XTTS-v2 — tijoratda ishlatib bo'lmaydi. Whisper (MIT), Piper (MIT), faster-whisper (MIT) mumkin. NLLB — CC-BY-NC! Tijorat uchun MADLAD-400 (Apache 2.0) yoki LLM (Qwen — Apache 2.0) ishlatiladi |
| **DRM** (Netflix va h.k.) | Tizim ovozini ushlash orqali ishlaydi, video oqimiga tegmaymiz. Tarjima faqat foydalanuvchining shaxsiy foydalanishi uchun |

---

## 4. Ish ketma-ketligi (roadmap)

### 0-bosqich — Tadqiqot va tanlov (1 hafta)
- [ ] Test korpusi yig'ish: 10–15 ta qisqa klip (ingliz, rus, turk, koreys kinolari, YouTube podkast), har biriga etalon subtitr.
- [ ] ASR modellarini solishtirish: whisper small / medium / large-v3-turbo. O'lchanadigan narsalar: WER, tezlik, til aniqlash aniqligi.
- [ ] MT modellarini solishtirish: NLLB 600M / 1.3B, MADLAD-400 3B, Qwen/Gemma (Ollama). Mezon: en→uz, ru→uz, en→ru uchun BLEU/COMET + ko'z bilan baholash.
- [ ] TTS modellarini tinglab solishtirish: Piper, MMS-TTS uz, XTTS-v2.
- **Natija:** modellar tanlovi va litsenziya bo'yicha qaror (shaxsiy/ochiq yoki tijorat).

### 1-bosqich — CLI prototip, B rejim (1–2 hafta)
- [ ] `lmt prepare video.mp4 --to uz` → `video.uz.srt`.
- [ ] Ketma-ketlik: ffmpeg → (Demucs) → VAD → faster-whisper (til avtomatik) → MT → SRT.
- [ ] `--voice` bayrog'i: TTS → tezlikka moslash → ducking → `video.uz.mka` (mpv/VLC'da qo'shimcha audio trek sifatida ochiladi).
- [ ] URL qo'llab-quvvatlash: `yt-dlp` orqali YouTube videosini yuklab, xuddi shu jarayondan o'tkazish.
- **Natija:** kinoni oldindan o'zbekchaga tarjima qilib ko'rish mumkin bo'ladi. Bu eng tez foyda beradigan bosqich.

### 2-bosqich — Jonli rejim, A rejim (2–3 hafta)
- [ ] Tizim ovozini ushlash (avval Windows WASAPI loopback, keyin macOS/Linux).
- [ ] Streaming ASR (LocalAgreement) + ketma-ket MT.
- [ ] Shaffof, doim ustida turadigan subtitr oynasi: shrift, o'lcham va joylashuvni sozlash, ikki tilli rejim.
- [ ] Jonli TTS + ducking. Tarjima ovozi alohida virtual audio qurilmaga yoki to'g'ridan-to'g'ri karnayga chiqadi.
- [ ] Kechikishni o'lchash va optimallash (maqsad: GPU'da 3 soniyadan kam).

### 3-bosqich — Desktop ilova va UX (2 hafta)
- [ ] Tauri yoki Qt ilova: tray ikonka, "Boshlash/To'xtatish", qaysi tilga tarjima qilishni tanlash, manba tili "Avto".
- [ ] Birinchi ishga tushirishda apparatni tekshirish va mos modellar to'plamini taklif qilish (Lite / Standard / Pro).
- [ ] Modellarni yuklab olish menejeri (birinchi marta yuklanadi, keyin to'liq oflayn).
- [ ] Qisqa tugmalar (hotkeys): subtitrni yoqish/o'chirish, ovozni yoqish/o'chirish, original ovoz balandligi.

### 4-bosqich — Brauzer kengaytmasi (1–2 hafta)
- [ ] Chrome/Firefox kengaytmasi YouTube'da tugma qo'shadi va lokal servisga WebSocket orqali ulanadi.
- [ ] Video pauza/tezlik/oldinga o'tkazish bilan sinxronlash.
- [ ] Prepare rejimi: YouTube videosini oldindan to'liq tarjima qilib, ovozni video bilan sinxron ijro etish (Yandex uslubi).

### 5-bosqich — O'zbek tili sifati (doimiy)
- [ ] Whisper'ni o'zbek datasetlarida fine-tune qilish (Common Voice, FLEURS, USC).
- [ ] Tabiiyroq o'zbekcha TTS ovozini o'rgatish (ayol + erkak ovozi).
- [ ] Kino tarjimasi uchun LLM promptlarini sozlash: so'zlashuv uslubi, qisqalik, ismlarni saqlash.

### 6-bosqich — Qo'shimcha imkoniyatlar
- [ ] Diarization: har bir personajga alohida ovoz.
- [ ] Ovozni klonlash (original aktyor ovozi tembrida).
- [ ] Subtitrlarni eksport qilish/tahrirlash, tarjima keshi (bir videoni qayta tarjima qilmaslik uchun).
- [ ] Android versiyasi (whisper.cpp + NLLB/Gemma mobil).

**Jami MVP (0–3-bosqichlar): taxminan 6–8 hafta, 1 dasturchi.**

---

## 5. Repo tuzilmasi (taklif)

```
localmultitranslator/
├── core/                 # Python yadro
│   ├── capture/          # wasapi.py, screencapture.py, pulse.py, file.py
│   ├── vad.py
│   ├── asr.py            # faster-whisper wrapper + streaming
│   ├── mt/               # nllb.py, llm_ollama.py, madlad.py
│   ├── tts/              # piper.py, mms.py, xtts.py
│   ├── mixer.py          # ducking, atempo
│   ├── pipeline.py       # live va prepare pipeline'lari
│   └── server.py         # WebSocket API (UI va kengaytma uchun)
├── cli/                  # `lmt prepare`, `lmt live`
├── app/                  # Tauri/Qt desktop UI + subtitr overlay
├── extension/            # Chrome/Firefox kengaytmasi
├── models/               # model manifest (URL, hash, hajm, litsenziya)
├── benchmarks/           # test kliplari va o'lchov skriptlari
└── docs/
```

---

## 6. Keyingi qadam

1-bosqichdan boshlash tavsiya etiladi: `lmt prepare` CLI. U 1–2 haftada real foyda beradi
(kinoni o'zbekcha subtitr va ovoz bilan ko'rish mumkin bo'ladi). Shu bilan birga barcha
modellar amalda sinab ko'riladi va keyingi jonli rejim uchun asos tayyor bo'ladi.

---

### Manbalar
- Yandex Browser — video tarjima: https://browser.yandex.com/help/en/search-and-browse/translators-settings
- Voice Over Translation: https://github.com/ilyhalight/voice-over-translation
- pyVideoTrans: https://github.com/jianchang512/pyvideotrans
- WhisperSubTranslate: https://github.com/Blue-B/WhisperSubTranslate
- whisper-burner: https://github.com/nkmnhan/whisper-burner
- Subtide: https://github.com/rennerdo30/subtide
- SubVela: https://github.com/zeta-loop/subvela
- Whishper: https://github.com/cross-zijie/whishper
- SpeakShift (whisper.cpp + NLLB + ffmpeg): https://dev.to/astonwilliams/speakshift-a-fully-local-desktop-app-powered-by-whispercpp-nllb-ffmpeg-ko5
- AI subtitrli pleyerlar sharhi: https://screenapp.io/blog/best-video-players-with-ai-subtitles
