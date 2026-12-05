"""Til kodlari: Whisper (ISO 639-1) <-> NLLB-200 (FLORES-200)."""
from __future__ import annotations

# Whisper kodi -> (NLLB kodi, nomi)
LANGS: dict[str, tuple[str, str]] = {
    "uz": ("uzn_Latn", "O'zbek"),
    "ru": ("rus_Cyrl", "Rus"),
    "en": ("eng_Latn", "Ingliz"),
    "tr": ("tur_Latn", "Turk"),
    "kk": ("kaz_Cyrl", "Qozoq"),
    "ky": ("kir_Cyrl", "Qirg'iz"),
    "tg": ("tgk_Cyrl", "Tojik"),
    "tk": ("tuk_Latn", "Turkman"),
    "az": ("azj_Latn", "Ozarbayjon"),
    "fa": ("pes_Arab", "Fors"),
    "ar": ("arb_Arab", "Arab"),
    "ko": ("kor_Hang", "Koreys"),
    "ja": ("jpn_Jpan", "Yapon"),
    "zh": ("zho_Hans", "Xitoy"),
    "hi": ("hin_Deva", "Hind"),
    "ur": ("urd_Arab", "Urdu"),
    "de": ("deu_Latn", "Nemis"),
    "fr": ("fra_Latn", "Fransuz"),
    "es": ("spa_Latn", "Ispan"),
    "it": ("ita_Latn", "Italyan"),
    "pt": ("por_Latn", "Portugal"),
    "uk": ("ukr_Cyrl", "Ukrain"),
    "pl": ("pol_Latn", "Polyak"),
    "nl": ("nld_Latn", "Golland"),
    "id": ("ind_Latn", "Indonez"),
    "vi": ("vie_Latn", "Vyetnam"),
    "th": ("tha_Thai", "Tay"),
}


# Matroska trek metama'lumotlari uchun ISO 639-2 kodlari
ISO639_2 = {
    "uz": "uzb", "ru": "rus", "en": "eng", "tr": "tur", "kk": "kaz", "ky": "kir", "tg": "tgk",
    "tk": "tuk", "az": "aze", "fa": "per", "ar": "ara", "ko": "kor", "ja": "jpn", "zh": "chi",
    "hi": "hin", "ur": "urd", "de": "ger", "fr": "fre", "es": "spa", "it": "ita", "pt": "por",
    "uk": "ukr", "pl": "pol", "nl": "dut", "id": "ind", "vi": "vie", "th": "tha",
}


def iso639_2(lang: str) -> str:
    return ISO639_2.get(lang, "und")


def nllb_code(lang: str) -> str:
    """'en' -> 'eng_Latn'. To'liq NLLB kodi berilsa, o'zini qaytaradi."""
    if "_" in lang:
        return lang
    try:
        return LANGS[lang][0]
    except KeyError:
        raise ValueError(
            f"'{lang}' tili NLLB jadvalida yo'q. lmt/langs.py ga qo'shing yoki to'liq kod bering (masalan 'eng_Latn')."
        ) from None


def lang_name(lang: str) -> str:
    return LANGS.get(lang, (None, lang))[1]


def same_language(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    try:
        return nllb_code(a) == nllb_code(b)
    except ValueError:
        return a == b
