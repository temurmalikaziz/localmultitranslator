"""O'zbekcha matndagi raqamlarni so'z bilan yozish (TTS uchun).

TTS modellari raqamlarni so'z bilan yozilgan matnda o'qitilgan; "15-da" ni "o'n beshda" deb berish
talaffuzni to'g'rilaydi.
"""
from __future__ import annotations

import re

_UNITS = ["nol", "bir", "ikki", "uch", "to'rt", "besh", "olti", "yetti", "sakkiz", "to'qqiz"]
_TENS = ["", "o'n", "yigirma", "o'ttiz", "qirq", "ellik", "oltmish", "yetmish", "sakson", "to'qson"]
_SCALES = [(10**12, "trillion"), (10**9, "milliard"), (10**6, "million"), (1000, "ming")]


def number_to_words(n: int) -> str:
    if n < 0:
        return "minus " + number_to_words(-n)
    if n < 10:
        return _UNITS[n]
    words: list[str] = []
    for value, name in _SCALES:
        if n >= value:
            q, n = divmod(n, value)
            words += ([] if (q == 1 and value == 1000) else [number_to_words(q)]) + [name]
    if n >= 100:
        q, n = divmod(n, 100)
        words += ([] if q == 1 else [_UNITS[q]]) + ["yuz"]
    if n >= 10:
        q, n = divmod(n, 10)
        words.append(_TENS[q])
    if n:
        words.append(_UNITS[n])
    return " ".join(words)


_NUM = re.compile(r"(?<![\w.,])(\d+)(?:[.,](\d+))?(%)?(?:-(\w+))?")


# Raqamga yopishib yoziladigan qo'shimchalar ("15-da" -> "o'n beshda"). Defisdan keyin boshqa so'z
# kelsa, raqam tartib son bo'ladi: "20-asr" -> "yigirmanchi asr", "2026-yil" -> "... oltinchi yil".
_AFFIXES = {"da", "ga", "ka", "qa", "ni", "ning", "dan", "gacha", "dagi", "ta", "tasi", "si", "i",
            "lar", "larda", "larni", "ra", "rda", "ida", "iga", "ini", "idan"}
_ORDINAL = {"chi", "nchi", "inchi"}


def _ordinal(words: str) -> str:
    return words + ("nchi" if words.endswith(("i", "a")) else "inchi")


def _replace(m: re.Match) -> str:
    whole, frac, pct, suffix = m.groups()
    if len(whole) > 15:
        return m.group(0)
    words = number_to_words(int(whole))
    if frac:
        words += " butun " + number_to_words(int(frac))
    if pct:
        words += " foiz"
    if suffix:
        low = suffix.lower()
        if low in _ORDINAL:
            words = _ordinal(words)
        elif low in _AFFIXES:
            words += suffix
        else:
            words = _ordinal(words) + " " + suffix
    return words


def normalize_numbers(text: str) -> str:
    return _NUM.sub(_replace, text)
